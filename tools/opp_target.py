"""Opponent modelling, step 3: does WHO a move targets help predict it?

    python tools/opp_target.py eval [--data data/opp_moves3.pkl]

The table is built by `python tools/opp_dataset.py --out data/opp_moves3.pkl`,
which now stores, per row, `t`: for every legal move (same order as `x`)
features about the
PLAYER the move hits, from the scoreboard and the turn order:
  cap_leader   captures a live piece of the opponent with the most points
  cap_weakest  captures from the opponent with the fewest points
  cap_next     captures from the player who moves next
  cap_prev     captures from the player who moved just before
  cap_rel      (victim points - own points) / 50 on a capture
  cap_revenge  captures from the player who last captured one of our pieces
  chk_leader / chk_next / chk_prev   gives check to such a player
  gain x cap_leader, gain x cap_next, gain x cap_revenge
  lead_x_cap   (own points - best other points) / 50 on a capture
  lead_x_gain  the same, times the captured value
`eval` fits H+E (the old best) and H+E+T (with these columns), 5 folds by
game, 3 seeds, paired gain with a game-clustered SE. Decision rule fixed
beforehand: kept only if the gain is > 0, > 2 SE and positive in every seed.
"""
import argparse
import glob
import os
import pickle
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

TNAMES = ["cap_leader", "cap_weakest", "cap_next", "cap_prev", "cap_rel", "cap_revenge",
          "chk_leader", "chk_next", "chk_prev", "gain_x_leader", "gain_x_next",
          "gain_x_revenge", "lead_x_cap", "lead_x_gain"]


def target_matrix(match, legal, last_capturer):
    """Target features (TNAMES) for each legal move of the player to move."""
    from foursight.pieces import Color
    from foursight.rules import is_square_attacked
    from foursight.ordering import _points
    order = list(Color)
    who = match.turn
    game = match.game
    act = list(game.active_players)
    opp = [c for c in act if c != who]
    pts = match.points
    best = max((pts[c] for c in opp), default=0)
    worst = min((pts[c] for c in opp), default=0)
    i = order.index(who)
    nxt = next((order[(i + k) % 4] for k in range(1, 4) if order[(i + k) % 4] in act), None)
    prv = next((order[(i - k) % 4] for k in range(1, 4) if order[(i - k) % 4] in act), None)
    rev = last_capturer.get(who)
    lead = (pts[who] - best) / 50.0
    rows = np.zeros((len(legal), len(TNAMES)), dtype=np.float32)

    for j, m in enumerate(legal):
        v = m.captured_piece
        live = v is not None and not v.zombie
        vc = v.color if live else None
        gain = _points(game, v) if live else 0
        r = rows[j]

        if live and vc != who:
            r[0] = pts[vc] >= best and vc in opp
            r[1] = pts[vc] <= worst
            r[2] = vc == nxt
            r[3] = vc == prv
            r[4] = (pts[vc] - pts[who]) / 50.0
            r[5] = vc == rev
            r[9] = gain * r[0]
            r[10] = gain * r[2]
            r[11] = gain * r[5]
            r[12] = lead
            r[13] = lead * gain

        game.make_move(m)

        try:
            for c in opp:
                if c not in game.active_players:
                    continue

                k = game.board.king_of(c)

                if k is not None and is_square_attacked(game.board, k.square, who):
                    r[6] += (pts[c] >= best)
                    r[7] += (c == nxt)
                    r[8] += (c == prv)
        finally:
            game.undo_move()

    return rows


def evaluate(a):
    from opp_model import Stack, fit, history_features, load
    from opp_model2 import paired
    names, rows = load(a.data)
    history_features(rows, names)
    ix = {n: i for i, n in enumerate(names)}
    keep = [r for r in rows if r.get("t") is not None and r["e"] is not None]
    print(f"{len(keep)} of {len(rows)} positions used (the rest have no engine score)")
    rows = keep
    games = sorted({r["game"] for r in rows})
    ug = {g: i for i, g in enumerate(games)}
    gi = np.array([ug[r["game"]] for r in rows])
    n = len(rows)
    scale = np.maximum(np.concatenate([r["x"] for r in rows[::10]]).std(axis=0), 1e-6)
    tscale = np.maximum(np.concatenate([r["t"] for r in rows[::10]]).std(axis=0), 1e-6)

    def feats(r, tt):
        cols = [(r["x"] / scale).astype(np.float64), r["h"], r["e"].astype(np.float64)]

        if tt:
            cols.append((r["t"] / tscale).astype(np.float64))

        return np.concatenate(cols, axis=1)

    verdict = []

    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        fold_of = dict(zip(games, rng.permutation(len(games)) % a.folds))
        frow = np.array([fold_of[r["game"]] for r in rows])
        ll = {k: np.full(n, np.nan) for k in ("HE", "HET")}
        w_last = None

        for k in range(a.folds):
            tr = np.where(frow != k)[0]
            te = np.where(frow == k)[0]

            for v, tt in (("HE", False), ("HET", True)):
                s_tr = Stack([feats(rows[i], tt) for i in tr], [rows[i]["chosen"] for i in tr])
                s_te = Stack([feats(rows[i], tt) for i in te], [rows[i]["chosen"] for i in te])
                w = fit(s_tr, a.lam)
                lp, _ = s_te.logprobs(s_te.X @ w)
                ll[v][te] = lp[s_te.pos]

                if v == "HET":
                    w_last = w

        g, se = paired(ll["HET"] - ll["HE"], gi, len(games), np.ones(n, bool))
        print(f"seed {seed}: HE {-np.nanmean(ll['HE']):.4f}  HET {-np.nanmean(ll['HET']):.4f}  gain {g:+.4f} +/- {se:.4f}", flush=True)
        verdict.append((g, se))
        print("  target weights (last fold, scaled units): " + "  ".join(
            f"{nm} {w:+.3f}" for nm, w in zip(TNAMES, w_last[-len(TNAMES):])))

        caps = np.array([float(r["x"][r["chosen"], ix["live_victim"]]) for r in rows])
        mask = caps > 0
        g2, se2 = paired(ll["HET"] - ll["HE"], gi, len(games), mask)
        print(f"  on moves that capture a live piece ({mask.sum()}): gain {g2:+.4f} +/- {se2:.4f}")

    ok = all(g > 0 and g > 2 * s for g, s in verdict)
    print("DECISION: " + ("PASS" if ok else "no (gain not > 0, > 2 SE and positive in every seed)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval"])
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--out", default="data/opp_target.pkl")
    ap.add_argument("--data", default="data/opp_moves3.pkl")
    ap.add_argument("--target", default="data/opp_target.pkl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lam", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    evaluate(a)


if __name__ == "__main__":
    main()
