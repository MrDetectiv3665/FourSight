"""
Is the parallel search (the "par" spec) really faster on this machine?

Searches the same middlegame position serially and with worker processes,
several times each, and prints the wall-clock seconds and whether the
scores agree. The first parallel run includes starting the workers and (on
PyPy) their warm-up, so look at the later runs.

    pypy tools/par_bench.py [--depth 3] [--round 9] [--repeat 5]
                            [--processes N]
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from foursight.arena import SearchPlayer  # noqa: E402
from foursight.parallel_search import ClockedSearcher  # noqa: E402
from foursight.replay import replay  # noqa: E402

GAME = os.path.join(os.path.dirname(__file__), "..", "data", "games",
                    "game_112545590.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--round", type=int, default=9)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    with open(GAME) as handle:
        rounds = []

        for row in handle.read().split("\n"):
            if row[:1].isdigit():
                rounds.append(row)

    text = "\n".join(rounds[:args.round])

    def fresh():
        """A new position and bot: no table or cache from an earlier run."""
        match = replay(text)
        bot = SearchPlayer(2, 1, evaluator="placement", qdepth=2,
                           quick_q=True, prune=True, tiered=True, beam=8,
                           qsee=True)
        bot._prepare(match)
        moves = sorted(match.legal_moves(),
                       key=lambda m: (m.from_square, m.to_square,
                                      str(m.promotion)))

        return bot, match.game, moves

    bot, game, moves = fresh()
    print(f"{len(moves)} root moves, depth {args.depth}, "
          f"{os.cpu_count()} logical CPUs, {args.processes} workers")

    serial, expected = [], None

    for i in range(args.repeat):
        bot, game, moves = fresh()
        began = time.perf_counter()
        scores = bot._score_root(game, moves, args.depth)
        serial.append(time.perf_counter() - began)
        expected = scores

    print("serial  :", " ".join(f"{t:.2f}" for t in serial), "s")

    searcher = ClockedSearcher(args.processes)
    par, same = [], True

    for i in range(args.repeat):
        bot, game, moves = fresh()
        bot.searcher = searcher
        searcher.prepare(game)             # a new position for the workers
        bot._deadline_epoch = time.time() + 1e9
        began = time.perf_counter()
        got = bot._score_root(game, moves, args.depth)
        par.append(time.perf_counter() - began)
        same = same and got == expected

    searcher.close()
    print("parallel:", " ".join(f"{t:.2f}" for t in par), "s")
    print("scores equal to serial:", same)
    print(f"speed-up (typical serial / typical parallel): "
          f"{sorted(serial)[len(serial) // 2] / sorted(par)[len(par) // 2]:.2f}x")


if __name__ == "__main__":
    main()
