"""
Does the bot play the checkmate when it has one?  Replays saved PGN games
(an arena folder), and at every position where the player to move has a
checkmate in one (a move after which mated_by_last_move is not empty) scores
the root moves with each spec at a fixed depth and counts how often the
chosen move (ties split evenly) is a checkmate.

    py tools/mate1_suite.py arenas\\games_arena_25 --depth 4
    py tools/mate1_suite.py DIR --specs placement:auto,placement:auto:mate1 --limit 200
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match, move_key  # noqa: E402
from foursight.ordering import order_tiered  # noqa: E402
from foursight.replay import entries, parse_move  # noqa: E402
from foursight.search import mated_by_last_move  # noqa: E402


def positions(path):
    text = open(path, encoding="utf-8").read()
    ents = entries("\n".join(
        l for l in text.splitlines() if l[:1].isdigit()))
    match = Match(walking_king_random=False)

    for ply, e in enumerate(ents, 1):
        if match.over:
            return

        if e in ("R", "S", "#"):
            continue

        tok = e[:-1] if e.endswith("T") or (
            e.endswith("R") and len(e) > 1) else e

        if not tok:
            continue

        game = match.game

        if match.turn in game.active_players and match.turn not in match.walking:
            me = match.turn
            mates = []

            for m in match.legal_moves():
                game.make_move(m)

                try:
                    if mated_by_last_move(game, me):
                        mates.append((m.from_square, m.to_square))
                finally:
                    game.undo_move()

            if mates:
                yield ply, match, set(mates)

        match.play(parse_move(match, tok))


def share_mate(spec, match, mates, depth):
    bot = make_factory(spec)(1)
    bot._prepare(match)
    game = match.game
    game.root_color = game.turn
    game.root_ply = len(game.history)
    moves = sorted(match.legal_moves(), key=move_key)
    order_tiered(game, moves)
    bot._native_sync(game)
    scores = bot._root_scores(game, moves, depth)
    best = max(scores)
    top = [m for m, s in zip(moves, scores) if s == best]
    hit = sum((m.from_square, m.to_square) in mates for m in top)

    return hit / len(top), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--specs", default="placement:auto,placement:auto:mate1")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    specs = args.specs.split(",")
    files = sorted(glob.glob(os.path.join(args.folder, "*.pgn")))
    n = 0
    tot = {s: [0.0, 0.0] for s in specs}       # all, sure wins
    sure = 0

    for path in files:
        for ply, match, mates in positions(path):
            n += 1
            res = {s: share_mate(s, match, mates, args.depth) for s in specs}
            is_sure = max(r[1] for r in res.values()) >= -1.02
            sure += is_sure

            for s, (share, _) in res.items():
                tot[s][0] += share
                tot[s][1] += share if is_sure else 0

            if args.limit and n >= args.limit:
                break

        if args.limit and n >= args.limit:
            break

    print(f"{n} positions with a mate in one ({sure} where the best move is a sure win), depth {args.depth}")

    for s in specs:
        print(f"  {s:34s} plays a mate: all {tot[s][0] / n:.3f}   "
              f"sure wins {tot[s][1] / max(sure, 1):.3f}")


if __name__ == "__main__":
    main()
