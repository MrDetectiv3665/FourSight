"""Opponent modelling, step 2: do the clock and the engine's own search score
add anything, and do they reveal differences between PLAYERS?

    python tools/opp_model2.py [--data data/opp_moves2.pkl] [--folds 5] [--seeds 1 2 3]

Built with tools/opp_dataset.py (engine scores at depth 2; clock fields for
games whose record has clocks). tools/opp_model.py stays as it was.

Models (all conditional logit, folds by GAME, per-player corrections fitted
without the test game):
  H    generic + recent history           (the baseline from opp_model.py)
  HE   H + engine score (gap to the best move, rank, is-best, log gap)
  HC   H + clock (fraction of the clock left, seconds the previous move took),
       each also times a few move features; only rows from clock games use it
  HEC  both
Per-player corrections, ridge toward zero: on all features ("player") and,
more powerful for a small sample, only on the 4 engine columns ("player-engine").

Decision rule (set before looking): a per-player correction counts only if its
paired gain over the model it corrects is positive, larger than 2 standard
errors, and positive in every seed. No gain -> stop the player-profiling branch.
"""

import argparse
import sys
import os
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opp_model import Stack, fit, history_features, load  # noqa: E402


def paired(delta, gi, ngames, mask):
    d = delta[mask]
    g = gi[mask]
    sums = np.bincount(g, weights=d, minlength=ngames)
    cnt = np.bincount(g, minlength=ngames)
    use = cnt > 0
    mean = d.sum() / mask.sum()
    res = sums[use] - mean * cnt[use]
    return mean, np.sqrt((res ** 2).sum()) / mask.sum()


def run(rows, names, a, seed, out_lines):
    ix = {n: i for i, n in enumerate(names)}
    games = sorted({r["game"] for r in rows})
    ug = {g: i for i, g in enumerate(games)}
    gi = np.array([ug[r["game"]] for r in rows])
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(games, rng.permutation(len(games)) % a.folds))
    frow = np.array([fold_of[r["game"]] for r in rows])
    n = len(rows)

    allx = np.concatenate([r["x"] for r in rows[::10]])
    scale = np.maximum(allx.std(axis=0), 1e-6)
    sel = [ix[k] for k in ("order_score", "order_rank", "blunder", "gain")]
    has_e = np.array([r["e"] is not None for r in rows])
    has_c = np.array([r["cl"] is not None for r in rows])

    def feats(r, e, c):
        x = (r["x"] / scale).astype(np.float64)
        cols = [x, r["h"]]

        if e:
            ee = r["e"].astype(np.float64) if r["e"] is not None else np.zeros((len(x), 4))
            cols.append(ee)

        if c:
            if r["cl"] is not None:
                frac, prev, base = r["cl"]
                c1 = np.array([frac - 0.5, np.log1p(prev) - 1.5])
            else:
                c1 = np.zeros(2)

            cols.append(np.concatenate([x[:, sel] * c1[0], x[:, sel] * c1[1]], axis=1))

        return np.concatenate(cols, axis=1)

    variants = {"H": (False, False), "HE": (True, False), "HC": (False, True), "HEC": (True, True)}
    ll = {k: np.full(n, np.nan) for k in variants}
    players = defaultdict(set)

    for r in rows:
        players[r["player"]].add(r["game"])

    eligible = {p for p, g in players.items() if p and len(g) >= a.min_games}
    pl = {}                     # (variant, kind, lam) -> loglik
    ptop = np.full(n, np.nan)
    hit = np.full(n, np.nan)
    ptop_cal = np.full(n, np.nan)
    ll_cal = np.full(n, np.nan)

    for k in range(a.folds):
        tr = np.where(frow != k)[0]
        te = np.where(frow == k)[0]
        fitted = {}

        for v, (e, c) in variants.items():
            if e and not has_e[tr].any():
                continue

            s_tr = Stack([feats(rows[i], e, c) for i in tr], [rows[i]["chosen"] for i in tr])
            s_te = Stack([feats(rows[i], e, c) for i in te], [rows[i]["chosen"] for i in te])
            w = fit(s_tr, a.lam)
            lp, p = s_te.logprobs(s_te.X @ w)
            ll[v][te] = lp[s_te.pos]
            fitted[v] = (w, e, c)

            if v == "HE":
                ptop[te] = np.maximum.reduceat(p, s_te.starts)
                hit[te] = [float(np.argmax(p[s:s + z]) == rows[i]["chosen"])
                           for s, z, i in zip(s_te.starts, s_te.sizes, te)]
                # one temperature, fitted on the training rows only
                lt = s_tr.X @ w
                best_t, best_l = 1.0, 1e9

                for t in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5):
                    lpt, _ = s_tr.logprobs(lt / t)
                    l = -lpt[s_tr.pos].mean()

                    if l < best_l:
                        best_t, best_l = t, l

                lpc, pc = s_te.logprobs((s_te.X @ w) / best_t)
                ll_cal[te] = lpc[s_te.pos]
                ptop_cal[te] = np.maximum.reduceat(pc, s_te.starts)

        for v, (w, e, c) in fitted.items():
            if v not in ("H", "HE"):
                continue

            for kind in ("player", "player-engine"):
                if kind == "player-engine" and v != "HE":
                    continue

                for lam in a.plam:
                    tgt = pl.setdefault((v, kind, lam), np.full(n, np.nan))

                    for p in eligible:
                        ptr = [i for i in tr if rows[i]["player"] == p]
                        pte = [i for i in te if rows[i]["player"] == p]

                        if not pte or len(ptr) < 50:
                            continue

                        s_tr = Stack([feats(rows[i], e, c) for i in ptr], [rows[i]["chosen"] for i in ptr])
                        s_te = Stack([feats(rows[i], e, c) for i in pte], [rows[i]["chosen"] for i in pte])

                        if kind == "player":
                            u = fit(s_tr, lam, offset=s_tr.X @ w)
                            score = s_te.X @ (w + u)
                        else:
                            cols = slice(s_tr.X.shape[1] - 4, s_tr.X.shape[1])
                            sub = Stack.__new__(Stack)
                            sub.__dict__.update(s_tr.__dict__)
                            sub.X = s_tr.X[:, cols]
                            u = fit(sub, lam, offset=s_tr.X @ w)
                            score = s_te.X @ w + s_te.X[:, cols] @ u

                        lp, _ = s_te.logprobs(score)
                        tgt[pte] = lp[s_te.pos]

    P = out_lines.append
    P(f"\n=== seed {seed}: {n} moves, {len(games)} games, {len(eligible)} players with >= {a.min_games} games")
    elig = np.array([r["player"] in eligible for r in rows])
    cm = has_c
    P(f"rows with clocks: {cm.sum()} ({len({rows[i]['game'] for i in np.where(cm)[0]})} games)")
    P("log loss (nats per move) and gain over H (paired, +/- clustered SE):")

    for label, mask in (("all moves", np.ones(n, bool)), ("clock games only", cm)):
        P(f"  [{label}: {mask.sum()} moves]")

        for v in variants:
            if np.isnan(ll[v]).all():
                continue

            g, se = paired(ll[v] - ll["H"], gi, len(games), mask) if v != "H" else (0, 0)
            P(f"    {v:4s} {-np.nanmean(ll[v][mask]):.4f}   gain over H {g:+.4f} +/- {se:.4f}")

    P("per-player corrections (eligible players), gain over the model they correct:")
    verdict = {}

    for (v, kind, lam), tgt in sorted(pl.items()):
        mask = ~np.isnan(tgt)

        if not mask.any():
            continue

        g, se = paired(tgt - ll[v], gi, len(games), mask)
        P(f"    {kind:14s} on {v:3s} lam {lam:<6g} {mask.sum():6d} moves  {g:+.4f} +/- {se:.4f}")
        verdict[(v, kind, lam)] = (g, se)

    ok = ~np.isnan(ptop)
    P(f"HE top-1 accuracy {hit[ok].mean():.3f}")
    P("calibration of HE's top probability (raw | after one temperature):")

    for lo, hi in zip([0, .1, .2, .3, .4, .5, .6, .8], [.1, .2, .3, .4, .5, .6, .8, 1.01]):
        m = ok & (ptop >= lo) & (ptop < hi)
        mc = ok & (ptop_cal >= lo) & (ptop_cal < hi)

        if m.sum() and mc.sum():
            P(f"  {lo:.1f}-{min(hi, 1):.1f}: raw n={m.sum():6d} pred {ptop[m].mean():.3f} obs {hit[m].mean():.3f} | "
              f"cal n={mc.sum():6d} pred {ptop_cal[mc].mean():.3f} obs {hit[mc].mean():.3f}")

    g, se = paired(ll_cal - ll["HE"], gi, len(games), ok)
    P(f"temperature scaling changes HE's log loss by {g:+.4f} +/- {se:.4f}")
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/opp_moves2.pkl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-games", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1e-4)
    ap.add_argument("--plam", type=float, nargs="+", default=[0.01, 0.03, 0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    names, rows = load(a.data)
    history_features(rows, names)
    lines = []
    verdicts = []

    for seed in a.seeds:
        verdicts.append(run(rows, names, a, seed, lines))
        print("\n".join(lines), flush=True)
        lines.clear()

    print("\n=== decision rule: per-player gain must be > 0, > 2 SE and positive in every seed")

    for key in sorted(verdicts[0]):
        gs = [v[key][0] for v in verdicts]
        ses = [v[key][1] for v in verdicts]
        passed = all(g > 0 and g > 2 * s for g, s in zip(gs, ses))
        print(f"  {key[1]:14s} on {key[0]:3s} lam {key[2]:<6g} gains "
              + " ".join(f"{g:+.4f}" for g in gs) + ("   PASS" if passed else "   no"))


if __name__ == "__main__":
    main()
