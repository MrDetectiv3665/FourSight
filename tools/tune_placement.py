"""
Small arena experiment: does the placement search beat the classic search
against the style bots?

    python tools/tune_placement.py                 # depth 1, 2 games per seating
    python tools/tune_placement.py --depth 2 --games 1 --max-plies 240

The seat of the engines is rotated through all four seats, the other three
seats being style bots (or random). Results are noisy with few games: read
them as a sanity check, not a measurement of strength.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import SearchPlayer, play_game  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.placement import PlacementParams  # noqa: E402
from foursight.styles import Hunter, Meddler, Revenant, Vulture  # noqa: E402

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


def opponents(seed):
    return [Vulture(seed), Hunter(seed + 1), Revenant(seed + 2), Meddler(seed + 3)]


def run(label, make_engine, depth, games, max_plies):
    placements, points, firsts, n = 0.0, 0.0, 0, 0
    started = time.perf_counter()

    for seat in range(4):
        for g in range(games):
            seed = 100 * seat + g
            styles = opponents(seed)
            # the three styles that are not rotated out take the other seats
            others = [s for i, s in enumerate(styles) if i != (seat + g) % 4]
            engine = make_engine(depth, seed)
            players = {}
            it = iter(others)

            for i, color in enumerate(SEATS):
                players[color] = engine if i == seat else next(it)

            outcome = play_game(players, None, max_plies=max_plies)
            color = SEATS[seat]
            placements += outcome.result.placements[color]
            points += outcome.result.points[color]
            firsts += outcome.result.placements[color] == 1.0
            n += 1

    print(f"{label:<34} games {n:>3}   avg place {placements / n:5.2f}   "
          f"avg points {points / n:6.1f}   firsts {firsts:>2}   "
          f"{time.perf_counter() - started:5.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--temperatures", default="10")
    ap.add_argument("--skip-classic", action="store_true")
    ap.add_argument("--configs", default=None,
                    help="depth:qplies:qbreadth[:p][:t][:beamN], comma separated, e.g. 1:0:3,2:2:2:p:beam8 "
                         "(p = prune obvious blunders) "
                         "(placement search; replaces --depth/--temperatures)")
    args = ap.parse_args()

    if args.configs:
        for cfg in args.configs.split(","):
            fields = cfg.split(":")
            prune = "p" in fields
            beam = next((int(x[4:]) for x in fields if x.startswith("beam")),
                        None)
            tiered = "t" in fields or beam is not None
            nums = [x for x in fields if x.isdigit()]
            d, q, b = (int(x) for x in nums)
            label = "".join([" prune" if prune else "",
                             " tiered" if tiered else "",
                             f" beam{beam}" if beam else ""])
            run(f"placement d{d} q{q} b{b}" + label,
                lambda depth, seed, q=q, b=b, prune=prune, tiered=tiered,
                beam=beam: SearchPlayer(
                    depth, seed, "placement", None, qdepth=q, qbreadth=b,
                    prune=prune, tiered=tiered, beam=beam),
                d, args.games, args.max_plies)

        return

    if not args.skip_classic:
        run("classic search", lambda d, s: SearchPlayer(d, s), args.depth,
            args.games, args.max_plies)

    for t in [float(x) for x in args.temperatures.split(",")]:
        params = PlacementParams(temperature=t)
        run(f"placement search (T={t:g})",
            lambda d, s, p=params: SearchPlayer(d, s, "placement", p),
            args.depth, args.games, args.max_plies)


if __name__ == "__main__":
    main()
