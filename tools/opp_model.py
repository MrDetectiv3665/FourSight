"""Stages 1-2 of opponent modelling: can a model predict which move a human
plays, and do the player, Elo or recent history help beyond a generic model?

    python tools/opp_model.py [--data data/opp_moves.pkl] [--folds 5] [--min-games 8]

Data: tools/opp_dataset.py (every legal move's ordering features + the move
played). Model: conditional logit, P(m) = softmax(w . x_m) over the legal moves.

  uniform   1 / number of legal moves
  generic   one w for everybody (L2)
  +elo      adds the Elo (z-score) times a few features
  +history  adds how the move relates to the player's previous move
  +player   a per-player correction on top of generic, ridge toward zero,
            fitted on that player's moves in OTHER games only
  all       +elo +history and the player correction

Folds are by GAME: a game is never in training and test together, and the
per-player correction for a test game is fitted without that game. Log loss
is nats per move (lower is better); differences are paired by move, with the
standard error computed over games (moves in one game are not independent).
"""

import argparse
import pickle
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize


def load(path):
    d = pickle.load(open(path, "rb"))
    return d["names"], d["rows"]


def history_features(rows, names):
    """Per row: relation of each legal move to the player's previous choice
    (same game and colour). Columns: same piece kind as before, a capture
    right after a capture, a check right after a check."""
    ix = {n: i for i, n in enumerate(names)}
    kinds = [ix[n] for n in names if n.startswith("k_")]
    last = {}

    for r in rows:
        key = (r["game"], r["color"])
        x = r["x"]
        prev = last.get(key)

        if prev is None:
            r["h"] = np.zeros((len(x), 3), dtype=np.float32)
        else:
            same = x[:, kinds] @ prev["kind"]
            cap = x[:, ix["live_victim"]] * prev["cap"]
            chk = (x[:, ix["checked"]] > 0) * prev["chk"]
            r["h"] = np.stack([same, cap, chk], axis=1).astype(np.float32)

        c = x[r["chosen"]]
        last[key] = {"kind": c[kinds], "cap": c[ix["live_victim"]],
                     "chk": float(c[ix["checked"]] > 0)}


class Stack:
    """Rows glued into one matrix with segment offsets (fast softmax)."""

    def __init__(self, xs, chosen):
        self.sizes = np.array([len(x) for x in xs])
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]])
        self.X = np.concatenate(xs).astype(np.float64)
        self.pos = self.starts + np.array(chosen)
        self.seg = np.repeat(np.arange(len(xs)), self.sizes)

    def logprobs(self, s):
        m = np.maximum.reduceat(s, self.starts)
        e = np.exp(s - m[self.seg])
        z = np.add.reduceat(e, self.starts)
        return s - (m + np.log(z))[self.seg], e / z[self.seg]


def fit(st, lam, offset=None, w0=None):
    d = st.X.shape[1]
    off = np.zeros(len(st.X)) if offset is None else offset
    n = len(st.sizes)

    def f(w):
        lp, p = st.logprobs(st.X @ w + off)
        loss = -lp[st.pos].mean() + lam * w @ w
        g = p.copy()
        g[st.pos] -= 1.0
        grad = st.X.T @ g / n + 2 * lam * w
        return loss, grad

    res = minimize(f, np.zeros(d) if w0 is None else w0, jac=True,
                   method="L-BFGS-B", options={"maxiter": 300})
    return res.x


def chosen_logprob(st, w, offset=None):
    s = st.X @ w + (0 if offset is None else offset)
    lp, _ = st.logprobs(s)
    return lp[st.pos], lp, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/opp_moves.pkl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-games", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1e-4)
    ap.add_argument("--plam", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    names, rows = load(a.data)
    history_features(rows, names)
    ix = {n: i for i, n in enumerate(names)}
    games = sorted({r["game"] for r in rows})
    rng = np.random.default_rng(a.seed)
    fold_of = dict(zip(games, rng.permutation(len(games)) % a.folds))

    # features: standardised (scale only; positive columns stay positive)
    allx = np.concatenate([r["x"] for r in rows[::10]])
    scale = np.maximum(allx.std(axis=0), 1e-6)
    elos = np.array([r["elo"] for r in rows])
    elo_med = np.median(elos[elos > 0])
    elo_sd = elos[elos > 0].std()
    elo_sel = [ix[n] for n in ("order_score", "order_rank", "blunder", "gain",
                               "to_loss", "threat", "checked", "centre_gain")]

    def base(r):
        return (r["x"] / scale).astype(np.float64)

    def with_elo(r):
        z = ((r["elo"] or elo_med) - elo_med) / elo_sd
        x = base(r)
        return np.concatenate([x, x[:, elo_sel] * z], axis=1)

    def with_hist(r):
        return np.concatenate([base(r), r["h"]], axis=1)

    def with_both(r):
        z = ((r["elo"] or elo_med) - elo_med) / elo_sd
        x = base(r)
        return np.concatenate([x, x[:, elo_sel] * z, r["h"]], axis=1)

    count = defaultdict(set)

    for r in rows:
        count[r["player"]].add(r["game"])

    eligible = {p for p, g in count.items() if p and len(g) >= a.min_games}
    print(f"{len(rows)} moves, {len(games)} games, {len(count)} players; "
          f"{len(eligible)} players with >= {a.min_games} games "
          f"({sum(1 for r in rows if r['player'] in eligible)} moves)")

    n = len(rows)
    out = {k: np.full(n, np.nan) for k in
           ("uniform", "generic", "elo", "hist", "player", "all")}
    top = np.full(n, np.nan)
    ptop = np.full(n, np.nan)
    pl_best = {lam: np.full(n, np.nan) for lam in a.plam}
    all_pl = {lam: np.full(n, np.nan) for lam in a.plam}
    out["uniform"] = np.array([-np.log(len(r["x"])) for r in rows])
    frow = np.array([fold_of[r["game"]] for r in rows])

    for k in range(a.folds):
        tr = np.where(frow != k)[0]
        te = np.where(frow == k)[0]

        def stacked(idx, featfn):
            return Stack([featfn(rows[i]) for i in idx], [rows[i]["chosen"] for i in idx])

        models = {}

        for key, fn in (("generic", base), ("elo", with_elo), ("hist", with_hist),
                        ("all", with_both)):
            s_tr, s_te = stacked(tr, fn), stacked(te, fn)
            w = fit(s_tr, a.lam)
            lp, full, _ = chosen_logprob(s_te, w)
            out[key][te] = lp
            models[key] = (w, fn)

            if key == "generic":
                _, p = s_te.logprobs(s_te.X @ w)
                ptop[te] = np.maximum.reduceat(p, s_te.starts)
                top[te] = [float(np.argmax(p[s:s + z]) == rows[i]["chosen"])
                           for s, z, i in zip(s_te.starts, s_te.sizes, te)]

        # per-player corrections on top of 'generic' and of 'all'
        for tag, key in (("pl", "generic"), ("all_pl", "all")):
            w, fn = models[key]

            for lam in a.plam:
                target = pl_best if tag == "pl" else all_pl

                for p in eligible:
                    ptr = [i for i in tr if rows[i]["player"] == p]
                    pte = [i for i in te if rows[i]["player"] == p]

                    if not pte or len(ptr) < 50:
                        continue

                    s_tr = Stack([fn(rows[i]) for i in ptr], [rows[i]["chosen"] for i in ptr])
                    s_te = Stack([fn(rows[i]) for i in pte], [rows[i]["chosen"] for i in pte])
                    u = fit(s_tr, lam, offset=s_tr.X @ w)
                    lp, _, _ = chosen_logprob(s_te, w + u)
                    target[lam][pte] = lp

        print(f"fold {k + 1}/{a.folds} done", flush=True)

    # --- report
    gid = np.array([r["game"] for r in rows])
    ug = {g: i for i, g in enumerate(games)}
    gi = np.array([ug[g] for g in gid])

    def paired(a_, b_, mask):
        d = (a_ - b_)[mask]                 # loglik difference, a better if > 0
        g = gi[mask]
        sums = np.bincount(g, weights=d, minlength=len(games))
        cnt = np.bincount(g, minlength=len(games))
        use = cnt > 0
        mean = d.sum() / mask.sum()
        # cluster-robust SE of the ratio estimator
        res = sums[use] - mean * cnt[use]
        se = np.sqrt((res ** 2).sum()) / mask.sum()
        return mean, se

    allm = np.ones(n, bool)
    elig = np.array([r["player"] in eligible for r in rows])
    print("\nlog loss, nats per move (lower is better); first the uniform baseline")

    for label, mask in (("all moves", allm), (f"players with >= {a.min_games} games", elig)):
        print(f"\n[{label}: {mask.sum()} moves]")
        print(f"  uniform {-out['uniform'][mask].mean():.4f}")

        for key in ("generic", "elo", "hist", "all"):
            m, se = paired(out[key], out["uniform"], mask)
            ml = -out[key][mask].mean()
            g, gse = paired(out[key], out["generic"], mask)
            print(f"  {key:8s} {ml:.4f}   vs uniform {m:+.4f} +/- {se:.4f}"
                  f"   vs generic {g:+.4f} +/- {gse:.4f}")

    print(f"\n[per-player correction, rows of the {elig.sum()} eligible-player moves with a fit]")

    for tag, tgt, ref in (("player on generic", pl_best, "generic"), ("player on all", all_pl, "all")):
        for lam in a.plam:
            mask = ~np.isnan(tgt[lam])
            g, gse = paired(tgt[lam], out[ref], mask)
            print(f"  {tag:18s} lam {lam:<6g} {mask.sum():6d} moves   vs {ref}: {g:+.4f} +/- {gse:.4f}")

    ok = ~np.isnan(top)
    print(f"\ngeneric top-1 accuracy {top[ok].mean():.3f}; uniform would be "
          f"{np.mean([1 / len(r['x']) for r in rows]):.3f}")
    print("calibration of generic (predicted probability of its top move, observed hit rate):")
    bins = [0, .1, .2, .3, .4, .5, .6, .8, 1.01]

    for lo, hi in zip(bins, bins[1:]):
        m = ok & (ptop >= lo) & (ptop < hi)

        if m.sum():
            print(f"  {lo:.1f}-{min(hi, 1):.1f}: n={m.sum():6d} predicted {ptop[m].mean():.3f} observed {top[m].mean():.3f}")

    el = np.array([r["elo"] for r in rows])
    qs = np.quantile(el[el > 0], [1 / 3, 2 / 3])
    print("\ngeneric vs uniform by Elo third (does stronger play mean more predictable?):")

    for lab, m in (("low", (el > 0) & (el <= qs[0])), ("mid", (el > qs[0]) & (el <= qs[1])),
                   ("high", el > qs[1])):
        g, gse = paired(out["generic"], out["uniform"], m)
        print(f"  {lab:5s} n={m.sum():6d} gain {g:+.4f} +/- {gse:.4f}, top-1 {top[m].mean():.3f}")


if __name__ == "__main__":
    main()
