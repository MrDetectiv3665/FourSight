"""Two-player root pruning (`rootprune`) against the unpruned native search,
on two-player positions of real games.

  A. same move order, fresh table, fixed depth: every score the pruned search
     calls exact must equal the unpruned score; a bound must be a true upper
     bound strictly below the best; the best score and the set of best moves
     must be the same.
  B. iterative deepening as the bot runs it (each mode orders the next depth
     by its own scores, the table is kept): nodes, seconds, and whether the
     last depth picks the same move.

    python tools/rootprune_check.py --per-game 2 --max-positions 40 --depth 4
    python tools/rootprune_check.py --spec placement:auto:beam6 --depth 5
"""

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import native_check_m3 as m3  # noqa: E402
import twoplayer_survey as ts  # noqa: E402
from foursight import native  # noqa: E402
from foursight.replay import replay  # noqa: E402

EPS = 1e-9


def eligible_positions(paths, per_game, stride=1, seed=1, need_cut=False):
    """[(path, entries_played)] where the mover faces an eligible position."""
    import random

    rng = random.Random(seed)
    out = []

    for path in paths:
        text = open(path, encoding="utf-8").read()
        body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
        found = []
        count = [0]

        def on_entry(number, entry, match):
            count[0] += 1

            if (ts.eligible(match) and count[0] % stride == 0
                    and (not need_cut or ts.cuttable(match))):
                found.append(count[0])

        try:
            replay(body, on_entry=on_entry)
        except Exception:
            continue

        rng.shuffle(found)
        out += [(path, c) for c in found[:per_game]]

    return out


def fixed(ng, game, moves, depth, bounds):
    ng.sync(game)
    ng.reset(True)
    scores, stats = ng.score_root(moves, depth, 0.0, bounds)
    return scores, ng.last_exact, stats["nodes"]


def part_a(positions, depth, spec):
    m3.SPEC = spec
    bad = {"exact_mismatch": 0, "cut_above_true": 0, "true_not_below_best": 0,
           "best_set": 0, "no_flags": 0}
    n = nb = moves_total = 0
    nodes = {False: 0, True: 0}
    ng = None

    for path, count in positions:
        made = m3.setup(path, count)

        if made is None:
            continue

        bot, match, game, moves = made

        if native.unsupported(game):
            continue

        ng = ng or native.NativeGame(game)

        for d in range(1, depth + 1):
            full, _, n_full = fixed(ng, game, moves, d, False)
            cut, exact, n_cut = fixed(ng, game, moves, d, True)
            n += 1
            nodes[False] += n_full
            nodes[True] += n_cut

            if exact is None:
                bad["no_flags"] += 1
                continue

            best = max(full)
            best_cut = max(cut)
            moves_total += len(moves)

            for i, (a, b, ok) in enumerate(zip(full, cut, exact)):
                if ok:
                    if abs(a - b) > EPS:
                        bad["exact_mismatch"] += 1
                else:
                    nb += 1

                    if b < a - EPS:
                        bad["cut_above_true"] += 1   # informational: b is no bound

                    if a > best_cut - 0.001 + EPS:
                        bad["true_not_below_best"] += 1

            top_full = {i for i, x in enumerate(full) if x == best}
            top_cut = {i for i, x in enumerate(cut) if x == best_cut}

            if abs(best - best_cut) > EPS or top_full != top_cut:
                bad["best_set"] += 1

    return n, nb, moves_total, bad, nodes


def iterative(ng, game, moves, depth, bounds):
    ng.sync(game)
    ng.reset(True)
    order = list(moves)
    started = time.perf_counter()
    nodes = 0
    scores = None

    for d in range(1, depth + 1):
        scores, stats = ng.score_root(order, d, 0.0, bounds)
        nodes = stats["nodes"]
        idx = sorted(range(len(order)), key=lambda i: -scores[i])
        last = (order, scores)
        order = [order[i] for i in idx]

    elapsed = time.perf_counter() - started
    best = max(last[1])
    picks = {id(m) for m, s in zip(*last) if s == best}
    return picks, nodes, elapsed


def part_b(positions, depth, spec):
    m3.SPEC = spec
    rows = []
    ng = None

    for path, count in positions:
        made = m3.setup(path, count)

        if made is None:
            continue

        bot, match, game, moves = made

        if native.unsupported(game):
            continue

        ng = ng or native.NativeGame(game)
        pa, na, ta = iterative(ng, game, moves, depth, False)
        pb, nb, tb = iterative(ng, game, moves, depth, True)
        rows.append((na, nb, ta, tb, bool(pa & pb), pa == pb))

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="placement:auto")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--max-positions", type=int, default=40)
    ap.add_argument("--games", default="data/games/game_*.txt")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--cuttable", action="store_true",
                    help="only positions where the two totals sum to -3")
    a = ap.parse_args()
    paths = sorted(glob.glob(a.games))
    positions = eligible_positions(paths, a.per_game, need_cut=a.cuttable)[:a.max_positions]
    print(f"build: {native.loaded_path()}; spec {a.spec}; {len(positions)} "
          f"two-player positions, depth 1..{a.depth}")
    n, nb, mt, bad, nodes = part_a(positions, a.depth, a.spec)
    print(f"A. {n} searches; {nb}/{mt} root moves came back as bounds "
          f"({nb / max(mt, 1):.0%})")
    print("   violations:", bad)
    print(f"   nodes unpruned {nodes[False]}, pruned {nodes[True]} "
          f"({nodes[True] / max(nodes[False], 1):.2f}x)")

    if a.skip_b:
        return

    rows = part_b(positions, a.depth, a.spec)
    na = sum(r[0] for r in rows)
    nb = sum(r[1] for r in rows)
    ta = sum(r[2] for r in rows)
    tb = sum(r[3] for r in rows)
    print(f"B. iterative to depth {a.depth}, {len(rows)} positions: nodes(last depth) "
          f"{na} -> {nb} ({nb / max(na, 1):.2f}x); seconds {ta:.1f} -> {tb:.1f} "
          f"({tb / max(ta, 1e-9):.2f}x)")
    print(f"   same best move set {sum(r[5] for r in rows)}/{len(rows)}; "
          f"share a best move {sum(r[4] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
