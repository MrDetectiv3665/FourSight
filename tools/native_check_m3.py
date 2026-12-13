"""
M3 of the native core: the whole search agrees with Python.  For positions
of real games the root moves are ordered as the bot orders them and scored
by SearchPlayer._score_root (Python) and by the library at the same depth,
with the same starting state (points, repetition counts, 50-move counter,
walking kings).  Compared: every root score (exactly), and the counters
(nodes, evaluations, table hits and stores, pruned moves, deepest depth).

    py tools/native_check_m3.py --depth 2 --per-phase 4
    py tools/native_check_m3.py --depth 3 --per-phase 2 --time
    py tools/native_check_m3.py --depth 3 --spec placement:auto:sched6-5-4

--spec checks another bot spec (a beam or a beam schedule, say). Positions the
library cannot search as Python does are counted as skipped, which for a
spec the library implements (fixed beam, schedule) must be 0: it would mean
the bot silently falls back to the Python search.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import depth_profile as dp  # noqa: E402
import equiv_check as eq  # noqa: E402
import tactic_suite as t  # noqa: E402
from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import move_key  # noqa: E402
from foursight.ordering import order_tiered  # noqa: E402
from foursight.replay import entries  # noqa: E402

SPEC = "placement:auto"


def setup(path, count):
    text = open(path, encoding="utf-8").read()
    ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
    match = t.prefix(ents, count)

    if match.over or match.turn not in match.game.active_players:
        return None

    bot = make_factory(SPEC)(1)
    bot._prepare(match)
    game = match.game
    game.root_color = game.turn
    game.root_ply = len(game.history)
    moves = sorted(match.legal_moves(), key=move_key)
    order_tiered(game, moves)

    return bot, match, game, moves


def compare(path, count, depth, ng_holder, timing):
    made = setup(path, count)

    if made is None:
        return None

    bot, match, game, moves = made

    if native.unsupported(game):
        return ("skip", native.unsupported(game))

    ng = ng_holder.setdefault("ng", None) or native.NativeGame(game)
    ng_holder["ng"] = ng
    ng.sync(game)

    started = time.perf_counter()
    want = bot._score_root(game, moves, depth)
    t_py = time.perf_counter() - started
    st = game.search_stats
    want_stats = dict(nodes=st.nodes, evaluations=st.evaluations,
                      tt_hits=st.tt_hits, tt_stores=st.tt_stores,
                      pruned=st.pruned, max_depth=st.max_depth)
    started = time.perf_counter()
    got, got_stats = ng.score_root(moves, depth)
    t_rs = time.perf_counter() - started

    return ("ok", want == got, want_stats == got_stats, want, got,
            want_stats, got_stats, t_py, t_rs)


def run(depth=2, per_phase=3, seed=7):
    """(positions, nodes, mismatches) of native vs Python searches."""
    holder, n, bad, nodes = {}, 0, 0, 0

    for path, count in eq.positions(per_phase, seed):
        r = compare(path, count, depth, holder, False)

        if r is None or r[0] == "skip":
            continue

        n += 1
        nodes += r[5]["nodes"]
        bad += not (r[1] and r[2])

    return n, nodes, bad


def main():
    global SPEC
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--per-phase", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--spec", default=SPEC)
    args = ap.parse_args()
    SPEC = args.spec

    if not native.available():
        sys.exit("library not built: cd native && cargo build --release")

    holder = {}
    n = bad = skipped = 0
    py_s = rs_s = nodes = 0

    for path, count in eq.positions(args.per_phase, args.seed):
        r = compare(path, count, args.depth, holder, args.time)

        if r is None:
            continue

        if r[0] == "skip":
            skipped += 1
            continue

        _, same_scores, same_stats, want, got, ws, gs, t_py, t_rs = r
        n += 1
        py_s += t_py
        rs_s += t_rs
        nodes += ws["nodes"]

        if not (same_scores and same_stats):
            bad += 1

            if bad <= 6:
                print("MISMATCH", os.path.basename(path), count,
                      "scores equal:", same_scores, "stats:", ws, gs)

                if not same_scores:
                    diff = [(i, a, b) for i, (a, b) in enumerate(
                        zip(want, got)) if a != b][:3]
                    print("   first differences (index, python, native):",
                          diff)

    print(f"{n} positions at depth {args.depth} ({skipped} skipped), "
          f"{nodes} nodes, {bad} mismatches")

    if args.time and rs_s:
        print(f"python {py_s:.1f} s, native {rs_s:.2f} s, x{py_s / rs_s:.0f}")

    fell_back = skipped and ("sched" in SPEC or "beam" in SPEC)

    if fell_back:
        print(f"FALLBACK: {skipped} positions would be searched by Python")

    sys.exit(1 if bad or fell_back else 0)


if __name__ == "__main__":
    main()
