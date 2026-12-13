"""Opponent model, calibrated: fit on all games, check by game-folds, save.

    python tools/opp_calibrate.py [--data data/opp_moves2.pkl] [--out data/opp_model.json]

Model = conditional logit on the ordering features, recent history, the depth-2
engine score, a few context terms (phase, number of free captures, capture gain
relative to the best capture, and flags x engine gap), then a monotone
(isotonic) map of the probability of its TOP move, the rest renormalised.
That map is what fixes the overconfidence: the logit alone says 0.89 for moves
humans play 0.60 of the time.

Fold results (by game; the map and the weights are fitted on the training
folds only) are printed before the final fit. The JSON holds plain lists
(weights, scales, the map's breakpoints) so a pure-Python reader can use it.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opp_model import Stack, fit, history_features, load  # noqa: E402


def make_features(names, scale):
    ix = {n: i for i, n in enumerate(names)}

    def ctx(r):
        X = r["x"]
        free = ((X[:, ix["live_victim"]] > 0) & (X[:, ix["to_loss"]] == 0)).astype(float)
        gain = X[:, ix["gain"]]
        nfree = free.sum()
        phase = r["ply"] / 300.0
        chk = (X[:, ix["checked"]] > 0).astype(float)
        return np.stack([free * phase, free * np.log1p(nfree), (gain - gain.max()) / 9.0 * (gain > 0),
                         free * (nfree > 1), X[:, ix["mate"]] * phase, chk, chk * phase], 1)

    def inter(r):
        X = r["x"]
        e = r["e"].astype(float)
        flags = np.stack([X[:, ix["mate"]] > 0, X[:, ix["checked"]] > 0, X[:, ix["live_victim"]] > 0,
                          (X[:, ix["live_victim"]] > 0) & (X[:, ix["to_loss"]] == 0),
                          X[:, ix["promotion"]] > 0, X[:, ix["castle"]] > 0], 1).astype(float)
        return np.concatenate([flags * e[:, [0]], flags * e[:, [2]]], 1)

    def feats(r):
        return np.concatenate([(r["x"] / scale).astype(float), r["h"], r["e"].astype(float),
                               ctx(r), inter(r)], 1)

    return feats


def top_map(st, w, rows):
    lp, p = st.logprobs(st.X @ w)
    top = np.maximum.reduceat(p, st.starts)
    hit = np.array([np.argmax(p[s:s + z]) == r["chosen"]
                    for s, z, r in zip(st.starts, st.sizes, rows)], float)
    return IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(top, hit)


def apply_map(st, p, iso):
    q = p.copy()

    for s, z in zip(st.starts, st.sizes):
        seg = p[s:s + z]
        t = int(np.argmax(seg))
        qt = min(max(float(iso.predict([seg[t]])[0]), 0.001), 0.999)
        new = seg * (1 - qt) / max(1 - seg[t], 1e-9)
        new[t] = qt
        q[s:s + z] = new

    return q


def ece(P, H):
    out = 0.0

    for lo in np.arange(0, 1, .1):
        m = (P >= lo) & (P < lo + .1)

        if m.sum():
            out += m.sum() * abs(P[m].mean() - H[m].mean())

    return out / len(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/opp_moves2.pkl")
    ap.add_argument("--out", default="data/opp_model.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lam", type=float, default=1e-4)
    a = ap.parse_args()
    names, rows = load(a.data)
    history_features(rows, names)
    x = np.concatenate([r["x"] for r in rows[::10]])
    scale = np.maximum(x.std(axis=0), 1e-6)
    feats = make_features(names, scale)
    games = sorted({r["game"] for r in rows})
    fold = dict(zip(games, np.random.default_rng(1).permutation(len(games)) % a.folds))
    L0, L1, P0, P1, H = [], [], [], [], []

    for k in range(a.folds):
        tr = [r for r in rows if fold[r["game"]] != k]
        te = [r for r in rows if fold[r["game"]] == k]
        st = Stack([feats(r) for r in tr], [r["chosen"] for r in tr])
        w = fit(st, a.lam)
        iso = top_map(st, w, tr)
        se = Stack([feats(r) for r in te], [r["chosen"] for r in te])
        _, p = se.logprobs(se.X @ w)
        q = apply_map(se, p, iso)
        L0.append(-np.log(p[se.pos]))
        L1.append(-np.log(q[se.pos]))

        for s, z, r in zip(se.starts, se.sizes, te):
            t = int(np.argmax(p[s:s + z]))
            P0.append(p[s + t])
            P1.append(q[s + t])
            H.append(t == r["chosen"])

    P0, P1, H = map(np.array, (P0, P1, H))
    print(f"held-out log loss {np.concatenate(L0).mean():.4f} before the map, "
          f"{np.concatenate(L1).mean():.4f} after; top-move calibration error {ece(P0, H):.4f} -> {ece(P1, H):.4f}")

    for lo, hi in zip([0, .2, .4, .5, .6, .7, .8], [.2, .4, .5, .6, .7, .8, 1.01]):
        for lab, P in (("before", P0), ("after ", P1)):
            m = (P >= lo) & (P < hi)

            if m.sum():
                print(f"  {lab} {lo:.1f}-{min(hi, 1):.1f}: n={m.sum():6d} predicted {P[m].mean():.3f} observed {H[m].mean():.3f}")

    st = Stack([feats(r) for r in rows], [r["chosen"] for r in rows])
    w = fit(st, a.lam)
    iso = top_map(st, w, rows)
    json.dump({"names": names, "scale": scale.tolist(), "weights": w.tolist(),
               "map_x": iso.X_thresholds_.tolist(), "map_y": iso.y_thresholds_.tolist(),
               "note": "features: x/scale, history(3), engine(4), context(7), flags x gap/is-best(12)"},
              open(a.out, "w"))
    print("wrote", a.out, "(", len(w), "weights )")


if __name__ == "__main__":
    main()
