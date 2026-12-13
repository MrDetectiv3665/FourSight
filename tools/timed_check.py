"""
Play one clocked game with a timed search player and report how deep it
searched each move and how its clock held up.

    py tools/timed_check.py --time 1+7 --players placement:auto:2,hunter,vulture,revenant
"""

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foursight.arena import play_game  # noqa: E402
from foursight.clock import TimeControl  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from play import make_factory  # noqa: E402

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


class Recorder:
    def __init__(self, inner):
        self.inner, self.rows = inner, []
        self.name = getattr(inner, "name", "bot")

    def choose(self, match, info):
        start = time.perf_counter()
        decision = self.inner.choose(match, info)
        took = time.perf_counter() - start
        last = getattr(self.inner, "last_search", None)

        if last:
            self.rows.append((match.ply, last["depth"], took, last))

        return decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", default="placement:auto:2,hunter,vulture,revenant")
    ap.add_argument("--time", default="1+7")
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    tc = TimeControl.parse(args.time.replace("+", "|"))
    specs = args.players.split(",")
    players = {
        c: Recorder(make_factory(s)(args.seed * 10 + i))
        for i, (c, s) in enumerate(zip(SEATS, specs))
    }
    outcome = play_game(players, tc, max_plies=args.max_plies)
    result = outcome.result

    for color, player in players.items():
        if not player.rows:
            continue

        depths = [d for _, d, _, _ in player.rows]
        times = [t for _, _, t, _ in player.rows]
        print(f"{color.name}: {len(depths)} moves, depth min/median/max "
              f"{min(depths)}/{statistics.median(depths)}/{max(depths)}, "
              f"time per move median {statistics.median(times):.2f}s "
              f"max {max(times):.2f}s, total {sum(times):.0f}s")

    for color, player in players.items():
        for ply, depth, took, last in player.rows:
            budget = last.get("budget")

            if budget is not None and took > budget * 1.5 + 0.2:
                print(f"  OVERRUN {color.name} ply {ply}: took {took:.2f}s, "
                      f"budget {budget:.2f}s, depth {depth}, "
                      f"nodes {last['nodes']}, in search {last['seconds']:.2f}s")

    print("reason:", result.reason, " plies:", result.plies)
    print("placements:", {c.name: result.placements[c] for c in SEATS})
    print("points:", {c.name: result.points[c] for c in SEATS})
    print("eliminated:", {c.name: r for c, r in outcome.match.eliminated.items()})
    print("clocks left:", {c.name: round(v, 1) for c, v in outcome.clocks.remaining.items()})


if __name__ == "__main__":
    main()
