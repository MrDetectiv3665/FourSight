"""
Average placement per bot from saved arena game records, with error bars.

    python tools/placement_report.py path/to/games_arena_1 [more dirs or files ...]
    python tools/placement_report.py DIR --only placement --baseline placement:2

A game gives each seat 1-4 (ties share the average place). Lower is better;
the expected value with no skill is 2.5. 'se' is the standard error of the
mean over that bot's games (about 1.1 / sqrt(games)); a gap between two bots
means something once it is about twice the sqrt of the squares of their se.
With --baseline, the last column is the bot's mean minus the baseline's mean
and the combined se of that difference.
"""

import argparse
import glob
import math
import os
import re
import sys

HEADER = re.compile(r'^\[(Red|Blue|Yellow|Green) "(.*)"\]')
RESULT = re.compile(r'^\[Result "(.*)"\]')


def read_games(paths):
    files = []

    for path in paths:
        if os.path.isdir(path):
            files += sorted(glob.glob(os.path.join(path, "**", "*.txt"),
                                      recursive=True))
            files += sorted(glob.glob(os.path.join(path, "**", "*.pgn"),
                                      recursive=True))
        else:
            files.append(path)

    games = []

    for path in files:
        names, result = {}, None

        for line in open(path, encoding="utf-8", errors="replace"):
            m = HEADER.match(line)

            if m:
                names[m.group(1)] = m.group(2)

            m = RESULT.match(line)

            if m:
                result = m.group(1)

            if line.startswith("1."):
                break

        if len(names) != 4 or not result:
            continue

        # "name: pts - name: pts - ..." (names may contain ':')
        points = [int(x) for x in re.findall(r": (-?\d+)(?: - |$)", result)]

        if len(points) != 4:
            continue

        games.append([(names[c], p) for c, p in
                      zip(("Red", "Blue", "Yellow", "Green"), points)])

    return games


def places(game):
    out = []

    for _, p in game:
        better = sum(1 for _, q in game if q > p)
        equal = sum(1 for _, q in game if q == p)
        out.append(better + (equal + 1) / 2)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--only", default="")
    ap.add_argument("--baseline", default="")
    args = ap.parse_args()

    games = read_games(args.paths)
    per = {}

    for g in games:
        for (name, _), place in zip(g, places(g)):
            per.setdefault(name, []).append(place)

    rows = []

    for name, xs in per.items():
        if args.only and not name.startswith(args.only):
            continue

        n = len(xs)
        mean = sum(xs) / n
        var = sum((x - mean) ** 2 for x in xs) / (n - 1) if n > 1 else 1.2
        rows.append((mean, name, n, math.sqrt(var / n)))

    rows.sort()
    base = next((r for r in rows if r[1] == args.baseline), None)
    print(f"{len(games)} games\n")
    print(f"{'bot':<46}{'games':>6}{'avg place':>11}{'se':>7}"
          + (f"{'vs ' + args.baseline:>20}" if base else ""))

    for mean, name, n, se in rows:
        line = f"{name:<46}{n:>6}{mean:>11.2f}{se:>7.2f}"

        if base and name != args.baseline:
            d = mean - base[0]
            dse = math.sqrt(se * se + base[3] ** 2)
            line += f"{d:>+13.2f} +- {dse:.2f}"

        print(line)


if __name__ == "__main__":
    main()
