"""
Can the bot finish a won endgame? Red has a king and a queen (or a rook)
against Blue's lone king; Yellow and Green are out. Blue defends with a
search of its own (and would happily stalemate Red's attack away: a
stalemated player gets 20 points). Reports how many Red moves each
checkmate took.

    py tools/endgame_test.py --piece queen --positions 12 --depth 2
    py tools/endgame_test.py --piece rook --depth 3 --max-moves 60
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import SearchPlayer, play_game  # noqa: E402
from foursight.game import Game  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.placement import PlacementParams  # noqa: E402
from foursight.pieces import Color, Piece, PieceType as P  # noqa: E402
from foursight.rules import is_in_check  # noqa: E402
from foursight.scoring import ScoringRules  # noqa: E402
from foursight.zobrist import compute_hash  # noqa: E402

R, B = Color.RED, Color.BLUE


def playable_squares():
    game = Game()

    return [
        chr(ord("a") + c) + str(r + 1)
        for r in range(14) for c in range(14)
        if game.board._is_playable(r, c)
    ]


def start_position(seed, piece, extra=0):
    rng = random.Random(seed)
    squares = playable_squares()

    while True:
        two = piece in ("queens", "rooks")
        picks = rng.sample(squares, (4 if two else 3) + extra)
        game = Game()
        kind = P.QUEEN if piece in ("queen", "queens") else P.ROOK

        if piece == "pawn":
            kind = P.PAWN
            picks[1] = rng.choice([q for q in squares if q[0] in "defghij"
                                   and 3 <= int(q[1:]) <= 6])
            if len(set(picks)) < len(picks):
                continue
        layout = [(R, P.KING, picks[0]), (R, kind, picks[1]),
                  (B, P.KING, picks[-1])]

        if two:
            layout.insert(2, (R, kind, picks[2]))   # ladder mate material

        extras = (Color.YELLOW, Color.GREEN)[:extra]
        layout += [(c, P.KING, picks[(3 if two else 2) + i])
                   for i, c in enumerate(extras)]
        layout = [(c, t, q) for c, t, q in layout]

        for i, (color, ptype, square) in enumerate(layout):
            game.board.add_piece(
                Piece(id=f"p{i}", color=color, type=ptype, square=square)
            )

        game.turn = R
        game.active_players = [R, B, *extras]
        game.board.hash = compute_hash(game)

        near = game.board._name_to_coords
        (r0, c0), (r1, c1) = near(picks[0]), near(picks[-1])

        kings = [game.board.king_of(c).square for c in game.active_players]
        spots = [near(k) for k in kings]
        apart = all(
            max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1
            for i, a in enumerate(spots) for b in spots[i + 1:]
        )

        if apart and not any(
            is_in_check(game.board, c) for c in game.active_players
        ):
            return game


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", choices=["queen", "rook", "queens", "rooks", "pawn"], default="queen")
    ap.add_argument("--extra-kings", type=int, default=0,
                    help="more lone kings (Yellow, Green) to play against")
    ap.add_argument("--keep-going", action="store_true",
                    help="no insufficient-material draw (play on to mate)")
    ap.add_argument("--positions", type=int, default=10)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--qdepth", type=int, default=1)
    ap.add_argument("--max-moves", type=int, default=60)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--mate-seconds", type=float, default=0.5,
                    help="think time of the two-player mating search (0 = off)")
    ap.add_argument("--weight", type=float, default=None,
                    help="mating_weight (0 = off; default as in placement.py)")
    args = ap.parse_args()

    params = (None if args.weight is None
              else PlacementParams(mating_weight=args.weight))
    results = []

    for seed in range(args.first_seed, args.first_seed + args.positions):
        game = start_position(seed, args.piece, args.extra_kings)
        rules = ScoringRules(insufficient_material_draw=not args.keep_going)
        match = Match(game, rules)
        players = {
            R: SearchPlayer(args.depth, seed, evaluator="placement",
                            params=params, qdepth=args.qdepth,
                            mate_seconds=args.mate_seconds),
            B: SearchPlayer(2, seed, evaluator="placement", qdepth=1),
            Color.YELLOW: SearchPlayer(2, seed, evaluator="placement", qdepth=1),
            Color.GREEN: SearchPlayer(2, seed, evaluator="placement", qdepth=1),
        }
        outcome = play_game(players, None, rules, max_plies=args.max_moves * 2,
                            game=game)
        result = outcome.result
        moves = (result.plies + 1) // 2
        mated = outcome.match.eliminated.get(B)
        results.append((seed, result.reason, mated, moves, result.points[R],
                        result.points[B]))
        print(f"seed {seed:3d}: {result.reason:12s} blue out: {mated}  "
              f"red moves {moves:3d}  points R {result.points[R]} "
              f"B {result.points[B]}", flush=True)

    mates = [m for _, _, out, m, _, _ in results if out == "checkmate"]
    print(f"\nmated {len(mates)}/{len(results)}"
          + (f", average {sum(mates) / len(mates):.1f} red moves" if mates
             else ""))


if __name__ == "__main__":
    main()
