"""
M1 of the native core: do the game state and the rules the search sees agree
with the Python ones?  Replays real games (data/games) and, at positions set
up the way a search sees them (placement evaluation, rules in the search):

  every position   insufficient_material, claim_position, draw_position
                   (points and exact places), has_legal_move of every
                   colour in the game, the walking-king moves of every
                   walking colour (same moves, same order)
  moves            at every --stride-th ply and in the last plies of a game,
                   every legal move of the player to move is made in both
                   implementations and compared: points after the move (the
                   multi-check bonus), the hash, mated_by_last_move,
                   walkers_mated_by_last_move, the 50-move counter after
                   step_counters and whether it is at its limit; then the move
                   is taken back and the state compared again.

    py tools/native_check_m1.py --games 20
    py tools/native_check_m1.py                 # all games
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight import native  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.replay import entries, parse_move  # noqa: E402
from foursight.rules import generate_all_legal_moves, has_legal_move  # noqa: E402
from foursight.draws import insufficient_material  # noqa: E402
from foursight.search import (  # noqa: E402
    mated_by_last_move, walkers_mated_by_last_move,
)
from foursight.treerules import (  # noqa: E402
    claim_position, draw_position, no_progress, step_counters,
    restore_counters, walking_king_moves_as,
)

COLORS = list(Color)


def replay_n(path):
    """Yield (ply, total plies, match)."""
    text = open(path, encoding="utf8").read()
    all_entries = entries("\n".join(
        l for l in text.splitlines() if l[:1].isdigit()))
    match = Match(walking_king_random=False)
    total = len(all_entries)

    yield 0, total, match

    for ply, entry in enumerate(all_entries, 1):
        who = match.turn

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R") and len(entry) > 1
        token = entry[:-1] if flagged or resigned else entry

        if flagged:
            match.flag(who)

        if not token:
            continue

        match.play(parse_move(match, token))

        if resigned and not match.over:
            match.resign(who)

        yield ply, total, match

        if match.over:
            break


def as_search_game(match):
    """The match's game with the settings a placement search sees."""
    game = match.game
    rules = match.rules

    game.evaluator = "placement"
    game.rules_in_search = True
    game.points = dict(match.points)
    game.capture_points = dict(rules.capture_points)
    game.check_points = {
        2: rules.double_check_points, 3: rules.triple_check_points,
    }
    game.draw_points = rules.draw_points
    game.insufficient_draw = rules.insufficient_material_draw
    game.rep_limit = rules.repetition_draw
    game.anchor = match._anchor
    game.anchor_count = match._anchor_count
    game.no_progress_limit = rules.no_progress_draw_moves
    game.claim_lead = rules.claim_win_lead
    game.live_king_points = rules.live_king_points
    game.walking = list(match.walking)
    game.walking_kings_move = rules.walking_kings_move
    game.walking_stalemate_pool = rules.walking_king_stalemate_pool

    return game


def terminal_py(position, game):
    """(totals, places) of a final position, by colour in Color order; the
    colours that are not in the game are None."""
    totals, places = [], []

    for c in COLORS:
        a = position.players.get(c)
        totals.append(None if a is None else float(a.points))
        places.append(None if a is None else a.expected_place)

    return totals, places


def terminal_rs(result, game):
    if result is None:
        return None

    totals, places = result
    keep = set(game.active_players)

    return (
        [t if c in keep else None for c, t in zip(COLORS, totals)],
        [p if c in keep else None for c, p in zip(COLORS, places)],
    )


def synthetic(game, ng, counts, report, tag):
    """Draw-by-material cases (kings only, a lone knight or bishop, two
    knights; two players or four) and a 50-move counter at its limit, made
    from a real position."""
    import copy
    import itertools

    base = copy.deepcopy(game)

    for players in (list(base.active_players), list(base.active_players)[:2]):
        pieces = [
            p for c in players for p in base.board.pieces_of_color(c)
            if p.type.name != "KING" and not p.zombie
        ]
        knights = [p for p in pieces if p.type.name == "KNIGHT"]
        sets = [[]] + [[p] for p in pieces[:8]] + [
            list(pair) for pair in itertools.combinations(knights, 2)
        ][:2] + [list(pair) for pair in itertools.combinations(pieces, 2)][:3]

        for keep in sets:
            g2 = copy.deepcopy(base)
            g2.active_players = list(players)
            squares = {p.square for p in keep}

            for c in COLORS:
                for p in list(g2.board.pieces_of_color(c)):
                    if p.type.name != "KING" and p.square not in squares:
                        g2.board.remove_piece(p.square)

            ng.sync(g2)
            a, b = insufficient_material(g2), ng.insufficient()
            counts["insufficient"] += a

            if a != b:
                report(tag, "insufficient (synthetic)", len(players),
                       sorted(p.type.name for p in keep), a, b)


def run(files, stride=4, tail=8):
    """Compare on `files`; returns (counts, number of mismatches)."""
    args = argparse.Namespace(stride=stride, tail=tail)

    counts = dict(positions=0, moves=0, mates=0, multi=0, walkers=0,
                  claims=0, draws=0, stuck=0, walk_moves=0, insufficient=0)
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
            else:
                ng.sync(game)

            counts["positions"] += 1
            tag = (os.path.basename(path), ply)

            # ---- position functions
            a, b = insufficient_material(game), ng.insufficient()
            counts["insufficient"] += a

            if a != b:
                report(tag, "insufficient", a, b)

            for kind, py in (("claim", claim_position(game)),
                             ("draw", draw_position(game))):
                want = None if py is None else terminal_py(py, game)
                got = terminal_rs(ng.terminal(kind), game)
                counts["claims" if kind == "claim" else "draws"] += (
                    py is not None)

                if want != got:
                    report(tag, kind, want, got)

            for color in game.active_players:
                a, b = has_legal_move(game, color), ng.has_legal(color)

                if a != b:
                    report(tag, "has_legal", color.name, a, b)

            for color in game.walking:
                want = [(m.from_square, m.to_square)
                        for m in walking_king_moves_as(game, color)]
                got = ng.walking_moves(color)
                counts["walk_moves"] += len(want)

                if want != got:
                    report(tag, "walking moves", color.name, want, got)

            if ply % 30 == 0:
                synthetic(game, ng, counts, report, tag)
                ng.sync(game)

            # ---- moves
            if game.turn not in game.active_players:
                continue

            if not (ply % args.stride == 0 or ply >= total - args.tail):
                continue

            mover = game.turn
            before = (game.board.hash, tuple(game.points[c] for c in COLORS))
            moves = list(generate_all_legal_moves(game, mover))

            if ply % 10 == 0 and game.anchor is not None:
                game.anchor_count = game.no_progress_limit - 1
                ng.set_counters(COLORS.index(game.anchor), game.anchor_count)

            for move in moves:
                ng.make(move)       # first: castling reads the rook's square
                game.make_move(move)
                counts["moves"] += 1

                state = ng.state()
                py_points = tuple(game.points[c] for c in COLORS)

                if (state[0], state[2]) != (game.board.hash, py_points):
                    report(tag, "after make", move.from_square,
                           move.to_square, py_points, state[2])

                if game.history[-1].points_gained != sum(
                        py_points) - sum(before[1]):
                    pass

                multi = py_points != tuple(
                    before[1][i] + (
                        game.history[-1].points_gained if COLORS[i] is mover
                        else 0)
                    for i in range(4))
                counts["multi"] += (
                    game.history[-1].points_gained
                    > (0 if move.captured_piece is None
                       or move.captured_piece.zombie
                       else game.capture_points[move.captured_piece.type]))

                mated = set(mated_by_last_move(game, mover))
                got = ng.mated_by_last_move(mover)
                counts["mates"] += bool(mated)

                if mated != got:
                    report(tag, "mated", move.from_square, move.to_square,
                           mated, got)

                if game.walking:
                    w = set(walkers_mated_by_last_move(game, mover))
                    g = ng.walkers_mated(mover)
                    counts["walkers"] += bool(w)

                    if w != g:
                        report(tag, "walkers mated", w, g)

                saved = step_counters(game, move)
                a0, c0, stuck = ng.step_counters()
                want_anchor = (-1 if game.anchor is None
                               else COLORS.index(game.anchor))
                counts["stuck"] += no_progress(game)

                if ((want_anchor, game.anchor_count, no_progress(game))
                        != (a0, c0, stuck)):
                    report(tag, "counters", move.from_square, move.to_square,
                           (want_anchor, game.anchor_count,
                            no_progress(game)), (a0, c0, stuck))

                restore_counters(game, saved)
                ng.set_counters(
                    -1 if saved[0] is None else COLORS.index(saved[0]),
                    saved[1])
                game.undo_move()
                ng.undo()

                if (game.board.hash, tuple(game.points[c] for c in COLORS)) \
                        != before:
                    report(tag, "python undo")

                if (ng.state()[0], ng.state()[2]) != before:
                    report(tag, "native undo", move.from_square,
                           move.to_square)

            del multi

    return counts, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--tail", type=int, default=8)
    args = ap.parse_args()

    if not native.available():
        sys.exit("library not built: cd native && cargo build --release")

    files = sorted(glob.glob("data/games/game_*.txt"))

    if args.games:
        files = files[:args.games]

    counts, bad = run(files, args.stride, args.tail)
    print(counts)
    print(f"{len(files)} games, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
