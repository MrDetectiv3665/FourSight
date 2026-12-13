"""
Report on a folder of games saved by tools/endgame_ab.py --save (or the
ab_<n>.txt files of the older harness).

    py tools/ab_report.py DIR [--min-ply 0]

Prints, per side (A / B): searches, depth shares, stop reasons (prediction,
stable, settled, timeout, fallback), budget used, median clock left at the
end and the share of seats under 2 s, and the final place of the alive seats
(the ranking by points over all four colours, ties share; the bot's goal).
B minus A is paired over starts (the two games of a start with the specs
swapped); without an EndgameStart header consecutive games are not paired
and the SE is over games.
"""

import argparse
import glob
import math
import os
import re
import statistics as st
from collections import Counter, defaultdict

COLORS = ("Red", "Blue", "Yellow", "Green")
# "5:d1Fp3 b0.30 u0.33 r30.0" (older: flags after d) or "5:d3 b1.00 u0.88 P4" (flags
# after u, r only with a clock)
ENTRY = re.compile(r"(\d+):d(\d+)([A-Za-z0-9.]*) b([\d.]+) u([\d.]+)(?: r(-?[\d.]+))?((?: [A-Za-z][\w.]*)*)(?=;|$)")


def tags(text):
    out = {}
    for m in re.finditer(r'^\[(\w+) "(.*)"\]$', text, re.M):
        out[m.group(1)] = m.group(2)
    return out


def points_of(result):
    """Final points of Red, Blue, Yellow, Green from a Result tag."""
    return [float(x) for x in re.findall(r": (-?[\d.]+)(?: - |$)", result)]


def load(folder):
    games = []

    for path in sorted(glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True)):
        text = open(path, encoding="utf-8", errors="replace").read()
        h = tags(text)

        if "Result" not in h or "Red" not in h:
            continue

        pts = points_of(h["Result"])
        side = {c: h[c][:1] for c in COLORS if c in h}
        searches = {c: ENTRY.findall(h.get("Search" + c, "")) for c in COLORS}
        alive = [c for c in COLORS if searches[c]]

        if len(pts) != 4 or not alive:
            continue

        place = {}
        for i, c in enumerate(COLORS):
            place[c] = (1 + sum(p > pts[i] for p in pts)
                        + sum(p == pts[i] for j, p in enumerate(pts) if j != i) / 2)

        games.append(dict(path=path, start=h.get("EndgameStart"), side=side,
                          searches=searches, alive=alive, place=place, pts=pts,
                          spec={c: h[c][2:] for c in COLORS if c in h}))
    return games


def pair_key(g, idx):
    return g["start"] or f"pair{idx // 2}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    args = ap.parse_args()
    games = load(args.folder)

    if not games:
        print("no games found")
        return

    stats = {s: dict(depth=Counter(), flags=Counter(), n=0, used=0.0, budget=0.0,
                     end=[], places=[]) for s in "AB"}
    perstart = defaultdict(lambda: {"A": [], "B": []})

    for idx, g in enumerate(games):
        for c in g["alive"]:
            s = g["side"][c]
            if s not in stats:
                continue
            st_ = stats[s]
            ent = g["searches"][c]
            for ply, d, flags, b, u, r, tail in ent:
                flags += tail.replace(" ", "")
                st_["n"] += 1
                st_["depth"][min(int(d), 6)] += 1
                st_["used"] += float(u)
                st_["budget"] += float(b)
                if "F" in flags:
                    st_["flags"]["fallback"] += 1
                for f in re.findall(r"[pP][\d.]+|S|C|T", flags):
                    st_["flags"][{"S": "stable", "C": "settled", "T": "timeout"}.get(f, "predicted")] += 1
            if ent and ent[-1][5]:
                st_["end"].append(float(ent[-1][5]))
            st_["places"].append(g["place"][c])
            perstart[pair_key(g, idx)][s].append(g["place"][c])

    print(f"{len(games)} games, {len(perstart)} starts")
    for s in "AB":
        x = stats[s]
        n = max(x["n"], 1)
        depth = " ".join(f"d{d}{'+' if d == 6 else ''} {100 * v / n:.1f}%"
                         for d, v in sorted(x["depth"].items()))
        flags = " ".join(f"{k} {100 * v / n:.1f}%" for k, v in x["flags"].most_common())
        end = x["end"] or [0.0]
        noclock = not x["end"]
        print(f"\n{s}: {x['n']} searches; mean place {st.mean(x['places']):.3f} over {len(x['places'])} seats")
        print(f"   depth: {depth}")
        print(f"   stops: {flags}")
        print(f"   budget used {100 * x['used'] / max(x['budget'], 1e-9):.0f}% of the allowed; "
              + ("no clock (fixed time per move)" if noclock else
               f"clock at last search: median {st.median(end):.1f} s, "
               f"under 2 s {100 * sum(e < 2 for e in end) / len(end):.0f}% of seats"))

    diffs = []
    for k, v in perstart.items():
        if v["A"] and v["B"]:
            diffs.append(st.mean(v["B"]) - st.mean(v["A"]))
    if len(diffs) > 1:
        mu = st.mean(diffs)
        se = st.stdev(diffs) / math.sqrt(len(diffs))
        print(f"\nB minus A final place: {mu:+.3f} +/- {se:.3f} (z {mu / se:+.2f}); "
              f"B better in {sum(d < 0 for d in diffs)}, A better in {sum(d > 0 for d in diffs)}, "
              f"level in {sum(d == 0 for d in diffs)} (n={len(diffs)} starts)")


if __name__ == "__main__":
    main()
