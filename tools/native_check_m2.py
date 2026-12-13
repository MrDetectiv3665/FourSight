"""
M2 of the native core: the evaluation, the tactical tests and the move
ordering agree with Python (bit for bit where floats are involved).  Replays
real games (data/games), sets each position up as a placement search sees
it (see native_check_m1.as_search_game) and compares:

  eval      evaluate_leaf / _stand / evaluate_mate / evaluate_terminal /
            draw_position: the utility and the expected place of every
            colour in the game; also on cut-down positions (a few pieces
            left) so the mating bonus is exercised

    py tools/native_check_m2.py --games 20
"""

import argparse
import copy
import glob
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foursight import native  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.draws import insufficient_material  # noqa: E402
from foursight.placement import evaluate_placement  # noqa: E402
from foursight.search import (  # noqa: E402
    evaluate_dead_end, evaluate_leaf, evaluate_mate, _stand,
)
from foursight.treerules import draw_position  # noqa: E402
from native_check_m1 import as_search_game, replay_n  # noqa: E402

COLORS = list(Color)


def py_vals(position, game):
    """(utility, place) by colour in Color order; None for colours out."""
    tot, place = [], []

    for c in COLORS:
        a = position.players.get(c)
        tot.append(None if a is None else a.total())
        place.append(None if a is None else a.expected_place)

    return tot, place


def rs_vals(result, game):
    keep = set(game.active_players)
    tot, place = result

    return (
        [t if c in keep else None for c, t in zip(COLORS, tot)],
        [p if c in keep else None for c, p in zip(COLORS, place)],
    )


def cut_down(game):
    """Variants of the position with few pieces left (kings plus a queen or
    rook or two for one colour, the rest bare or nearly)."""
    base = copy.deepcopy(game)
    colors = list(base.active_players)
    out = []

    for owner in colors:
        mine = [p for p in base.board.pieces_of_color(owner)
                if p.type.name in ("QUEEN", "ROOK", "DENOTED_QUEEN")
                and not p.zombie]

        for keep in ([mine[:1]] if mine else []) + ([mine[:2]] if len(mine) > 1 else []):
            for pawns in (0, 1):
                g2 = copy.deepcopy(base)
                squares = {p.square for p in keep}

                for target in colors:
                    if target is not owner:
                        ps = [p for p in g2.board.pieces_of_color(target)
                              if p.type.name == "PAWN"][:pawns]
                        squares |= {p.square for p in ps}

                for c in COLORS:
                    for p in list(g2.board.pieces_of_color(c)):
                        if p.type.name != "KING" and p.square not in squares:
                            g2.board.remove_piece(p.square)

                out.append(g2)

    return out[:4]


def compare_eval(game, ng, counts, report, tag):
    ng.sync(game)
    mover = game.turn if game.turn in game.active_players else \
        game.active_players[0]
    others = [c for c in game.active_players if c != mover]
    mask = {0: 0}
    cases = [("leaf", evaluate_leaf(game), ()), ("stand", _stand(game), ()),
             ("draw", draw_position(game), ())]

    for c in others[:2]:
        cases.append(("mate", evaluate_mate(game, mover, [c]),
                      (COLORS.index(mover), 1 << COLORS.index(c))))

    if len(others) >= 2:
        cases.append(("mate", evaluate_mate(game, mover, others[:2]),
                      (COLORS.index(mover),
                       sum(1 << COLORS.index(c) for c in others[:2]))))

    for what, position, args in cases:
        if what == "mate":
            got = ng.evaluate("mate", *args)
        else:
            got = ng.evaluate(what)

        counts["evals"] += 1
        want = py_vals(position, game)
        got = rs_vals(got, game)

        if want != got:
            report(tag, what, want, got)


def compare_dead_end(game, ng, counts, report, tag):
    """After a legal move and the turn handed on: the player to move is
    scored as mated or stalemated (whatever the position)."""
    from foursight.rules import generate_all_legal_moves

    if game.turn not in game.active_players:
        return

    ng.sync(game)
    moves = list(generate_all_legal_moves(game, game.turn))

    for move in moves[:2]:
        ng.make(move)
        game.make_move(move)
        ng.next_turn()
        game.next_turn()
        want = py_vals(evaluate_dead_end(game), game)
        got = rs_vals(ng.evaluate("dead_end"), game)
        counts["evals"] += 1

        if want != got:
            report(tag, "dead_end", want, got)

        game.undo_move()
        ng.undo()


def compare_tactics(game, ng, counts, report, tag, rng):
    """exchange_loss of every piece, most_threatened of every colour (with
    and without the first runner escaped) and the two blunder tests on the
    moves of the player to move."""
    from foursight.blunders import (
        exchange_loss, is_obvious_blunder, leaves_piece_hanging,
    )
    from foursight.rules import generate_all_legal_moves
    from foursight.search import most_threatened

    ng.sync(game)

    for color in game.active_players:
        for piece in game.board.pieces_of_color(color):
            if piece.zombie or piece.type.name == "KING":
                continue

            want = exchange_loss(game, piece.square, piece, color)
            got = ng.exchange_loss(piece.square)
            counts["exchange"] += 1

            if want != got:
                report(tag, "exchange_loss", piece.square, want, got)

        game.escaped = set()
        found = most_threatened(game, color)
        got = ng.most_threatened(color)
        counts["threatened"] += found is not None

        if (None if found is None else found.square) != got:
            report(tag, "most_threatened", color.name,
                   None if found is None else found.square, got)

        if found is not None:
            game.escaped = {id(found)}
            second = most_threatened(game, color)
            got = ng.most_threatened(color, 1 << ng.ids[id(found)])

            if (None if second is None else second.square) != got:
                report(tag, "most_threatened 2", color.name,
                       None if second is None else second.square, got)

            game.escaped = set()

    from foursight.ordering import order_tiered
    from foursight.search import quick_captures

    def key(m):
        return (m.from_square, m.to_square, m.promotion is not None,
                m.is_castle, m.is_en_passant)

    game.q_breadth, game.q_filter, game.escaped = 3, True, set()

    for color in game.active_players:
        want = [key(m) for m in quick_captures(game, color)]
        got = ng.quick_captures(color)
        counts["quick"] += 1
        counts["quick_moves"] += len(want)

        if want != got:
            report(tag, "quick_captures", color.name, want, got)

        if want:
            victim = quick_captures(game, color)[0].captured_piece
            game.escaped = {id(victim)}
            want = [key(m) for m in quick_captures(game, color)]
            got = ng.quick_captures(color, 3, 1 << ng.ids[id(victim)])
            game.escaped = set()

            if want != got:
                report(tag, "quick_captures escaped", color.name, want, got)

    if game.turn not in game.active_players:
        return

    moves = list(generate_all_legal_moves(game, game.turn))
    pm = list(moves)
    scores = order_tiered(game, pm)
    got_moves, got_scores = ng.order_tiered()
    counts["ordered"] += 1
    counts["ordered_moves"] += len(pm)

    if ([key(m) for m in pm], [scores[id(m)] for m in pm]) != (
            got_moves, got_scores):
        bad = next((i for i, (a, b) in enumerate(zip(
            [key(m) for m in pm], got_moves)) if a != b), None)
        report(tag, "order_tiered", len(pm), len(got_moves), bad,
               None if bad is None else (
                   key(pm[bad]), scores[id(pm[bad])], got_moves[bad],
                   got_scores[bad]))

    rng.shuffle(moves)
    caps = [m for m in moves if m.captured_piece is not None]
    sample = (moves[:8] + caps[:6])

    for move in sample:
        ng.make(move)
        game.make_move(move)
        a, b = is_obvious_blunder(game, move), ng.is_obvious_blunder()
        c, d = (leaves_piece_hanging(game, move, new_only=True),
                ng.leaves_piece_hanging())
        counts["blunders"] += 1
        counts["blunder_true"] += a
        counts["hanging_true"] += c

        if (a, c) != (b, d):
            report(tag, "blunder/hanging", move.from_square, move.to_square,
                   (a, c), (b, d))

        game.undo_move()
        ng.undo()

    if (ng.state()[0] != game.board.hash):
        report(tag, "state after tactics")


def run(files, stride=3):
    """Compare on `files`; returns (counts, number of mismatches)."""
    args = argparse.Namespace(stride=stride)

    counts = dict(positions=0, evals=0, cut=0, exchange=0, threatened=0,
                  blunders=0, blunder_true=0, hanging_true=0, quick=0,
                  quick_moves=0, ordered=0, ordered_moves=0)
    import random
    rng = random.Random(1)
    bad = 0

    def report(*what):
        nonlocal bad
        bad += 1

        if bad <= 12:
            print("MISMATCH", *what)

    for path in files:
        ng = None

        for ply, total, match in replay_n(path):
            game = as_search_game(match)

            if match.over:
                break

            if ng is None:
                ng = native.NativeGame(game)

            if ply % args.stride:
                continue

            counts["positions"] += 1
            tag = (os.path.basename(path), ply)
            compare_eval(game, ng, counts, report, tag)
            compare_dead_end(game, ng, counts, report, tag)
            compare_tactics(game, ng, counts, report, tag, rng)

            if ply % (args.stride * 8) == 0:
                for g2 in cut_down(game):
                    counts["cut"] += 1
                    compare_eval(g2, ng, counts, report, tag + ("cut",))

                ng.sync(game)

    return counts, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()

    if not native.available():
        sys.exit("library not built: cd native && cargo build --release")

    files = sorted(glob.glob("data/games/game_*.txt"))

    if args.games:
        files = files[:args.games]

    counts, bad = run(files, args.stride)
    print(counts)
    print(f"{len(files)} games, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
