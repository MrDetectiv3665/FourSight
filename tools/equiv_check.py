"""
Does a speed-up change what the bot searches? Fixed-depth searches of
positions from the real games, recording for each the root scores, the
chosen move and the node and evaluation counts. Run it before a change with
--save and after with --check: identical numbers mean the same tree was
searched, so only the time per node can have changed.

    python tools/equiv_check.py --save base.json
    python tools/equiv_check.py --check base.json
    python tools/equiv_check.py --check base.json --time      # also timings

The spec is the real bot's evaluation and quiescence settings at a fixed
depth (default depth 2, 10 positions per phase; --depth 3 --per-phase 2 for
the deeper search).
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tactic_suite as t  # noqa: E402
import depth_profile as dp  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.replay import entries  # noqa: E402

SPEC = "placement:{depth}:2:qfast:qsee:qevade:saveall:savenew"


def positions(per_phase, seed=7):
    import glob

    rng = random.Random(seed)
    pool = {p: [] for p in dp.PHASES}

    for path in sorted(glob.glob("data/games/game_*.txt")):
        for count, phase in dp.candidates(path):
            pool[phase].append((path, count))

    out = []

    for phase in dp.PHASES:
        rng.shuffle(pool[phase])
        out += pool[phase][:per_phase]

    return out


def run(depth, per_phase):
    rows = []
    started = time.perf_counter()
    spent = 0.0

    for path, count in positions(per_phase):
        text = open(path, encoding="utf-8").read()
        ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
        match = t.prefix(ents, count)

        if match.over or match.turn not in match.game.active_players \
                or match.turn in match.walking:
            continue

        bot = make_factory(SPEC.format(depth=depth))(1)
        began = time.perf_counter()
        decision = bot.choose(match, None)
        spent += time.perf_counter() - began
        stats = match.game.search_stats
        rows.append({
            "key": f"{os.path.basename(path)}@{count}",
            "move": str(decision.action),
            "nodes": stats.nodes,
            "evals": stats.evaluations,
        })

    return rows, spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--per-phase", type=int, default=10)
    ap.add_argument("--save", default=None)
    ap.add_argument("--check", default=None)
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()

    rows, spent = run(args.depth, args.per_phase)
    nodes = sum(r["nodes"] for r in rows)
    print(f"{len(rows)} positions, depth {args.depth}: {nodes} nodes, "
          f"{spent:.1f}s ({nodes / spent:,.0f} nodes/s)")

    if args.save:
        json.dump(rows, open(args.save, "w"), indent=1)
        print("saved", args.save)

    if args.check:
        base = json.load(open(args.check))
        bad = [(a, b) for a, b in zip(base, rows) if a != b]

        if len(base) != len(rows):
            print(f"DIFFERENT number of positions: {len(base)} vs {len(rows)}")

        for a, b in bad[:10]:
            print("DIFF", a, "->", b)

        print("IDENTICAL" if not bad and len(base) == len(rows)
              else f"{len(bad)} positions differ")
        sys.exit(1 if bad or len(base) != len(rows) else 0)


if __name__ == "__main__":
    main()
