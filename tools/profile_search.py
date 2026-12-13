"""
Where does search time go?  cProfile over fixed-depth searches of middlegame
positions taken from the real games.

    python tools/profile_search.py --depth 3 --positions 8
    python tools/profile_search.py --depth 2 --sort cumulative --top 30

CPython's profiler distorts small functions (call overhead), so read the
shares as a guide; confirm any change with tools/speed_bench.py under PyPy.
"""

import argparse
import cProfile
import glob
import os
import pstats
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tactic_suite as t  # noqa: E402
from foursight.replay import entries  # noqa: E402


def positions(count, first_round, last_round):
    files = sorted(glob.glob("data/games/game_*.txt"))
    out = []
    step = max(1, len(files) // count)

    for path in files[::step][:count]:
        lines = [l for l in open(path, encoding="utf-8").read().splitlines()
                 if l[:1].isdigit()]
        ents = entries("\n".join(lines))
        index = min(len(ents) - 4, 4 * (first_round + last_round) // 2)

        for offset in range(12):
            match = t.prefix(ents, index + offset)

            if (not match.over and match.turn in match.game.active_players
                    and match.turn not in match.walking):
                out.append(match)
                break

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--first-round", type=int, default=12)
    ap.add_argument("--last-round", type=int, default=40)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--sort", default="tottime")
    args = ap.parse_args()

    bot = t.make_bot(args)
    matches = positions(args.positions, args.first_round, args.last_round)
    nodes = evals = 0
    started = time.perf_counter()
    prof = cProfile.Profile()

    for match in matches:
        moves = sorted(match.legal_moves(), key=lambda m: tuple(t.key_of(m)))
        bot._prepare(match)
        prof.enable()
        bot._root_scores(match.game, moves, args.depth)
        prof.disable()
        st = match.game.search_stats
        nodes += st.nodes
        evals += st.evaluations

    wall = time.perf_counter() - started
    print(f"{len(matches)} positions, depth {args.depth}: {wall:.1f}s wall "
          f"(profiled), nodes {nodes}, evaluations {evals}")
    pstats.Stats(prof).strip_dirs().sort_stats(args.sort).print_stats(args.top)


if __name__ == "__main__":
    main()
