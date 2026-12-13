"""
Offline evaluation backtest on finished games.

For positions sampled from every game, the evaluation's strengths give
P(j finishes ahead of i) for each pair; the real final points say who did.
The weights of the evaluation are fitted by minimising pairwise log-loss.
Strength is linear in every weight, so each position is reduced to one
feature vector, once.

    python tools/eval_backtest.py                        # real games
    python tools/eval_backtest.py --every 8 --boots 200
    python tools/eval_backtest.py --test "../ab200/games_ab/*.txt"
        # also score on a second set of games (e.g. engine games), with
        # weights fitted on the first: does the fit carry over?

Features (see foursight.placement.strengths_of): material, development,
in-check, hanging pieces, king cover, king pressure, mating bonus. The
last four are not tuned in the bot (weight 0 or untuned); here they get a
fair test.

Reading it: games are the unit (positions of one game are correlated), so
the error bars are a bootstrap over GAMES. Real games are humans, not
bots, and final points include later checkmate/stalemate bonuses the search
does not see; treat the result as a direction, not a verdict.
"""

import argparse
import glob
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.pieces import Color  # noqa: E402
from foursight.placement import PlacementParams, strengths_of  # noqa: E402
from foursight.replay import replay  # noqa: E402

COLORS = tuple(Color)
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]

# name -> PlacementParams field; strength = base + sum(w[name] * feature)
FEATURES = (
    ("material", "material_weight", +1),
    ("develop", "development_weight", +1),
    ("check", "check_penalty", -1),
    ("hanging", "hanging_weight", -1),
    ("cover", "king_cover_weight", +1),
    ("pressure", "king_pressure_weight", -1),
    ("mating", "mating_weight", +1),
)
NAMES = [f[0] for f in FEATURES]

ZERO = dict(material_weight=0, development_weight=0, check_penalty=0,
            hanging_weight=0, king_cover_weight=0, king_pressure_weight=0,
            mating_weight=0)

# the bot's own settings: placement:auto:...:mat1.0:temp14 (the rest default)
BOT = {"T": 14.0, "material": 1.0, "develop": 0.3, "check": 1.0,
       "hanging": 0.0, "cover": 0.0, "pressure": 0.0, "mating": 6.0}


def features(game):
    """Per colour: [base] + one entry per FEATURES row, each the strength
    that feature adds at weight 1 (sign included)."""
    base = strengths_of(game, PlacementParams(**ZERO))
    cols = {c: [base[c]] for c in COLORS}

    for name, field, sign in FEATURES:
        one = strengths_of(game, PlacementParams(**{**ZERO, field: 1}))

        for c in COLORS:
            cols[c].append(one[c] - base[c])

    return [cols[c] for c in COLORS]


def collect(pattern, every, first_ply):
    games = []

    for path in sorted(glob.glob(pattern)):
        text = open(path, encoding="utf-8").read()
        body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
        samples = []
        last = [0]

        def on_entry(number, entry, match):
            ply = match.ply

            if ply >= first_ply and ply - last[0] >= every and \
                    match.game.active_players:
                last[0] = ply
                samples.append((ply, features(match.game)))

        try:
            match = replay(body, on_entry=on_entry)
        except Exception as e:               # a game that will not replay
            print("skipped", os.path.basename(path), e)
            continue

        final = [match.points[c] for c in COLORS]
        games.append((os.path.basename(path), final, samples))

    return games


def outcome(final, i, j):
    return 0.5 if final[i] == final[j] else (1.0 if final[j] > final[i] else 0.0)


def strengths(feats, w):
    return [f[0] + sum(w[n] * f[1 + k] for k, n in enumerate(NAMES))
            for f in feats]


def game_loss(game, w, phase=None):
    """(summed pairwise log-loss, pair count) over the game's samples."""
    _, final, samples = game
    total, n = 0.0, 0
    temp = w["T"]

    for ply, feats in samples:
        if phase and not (phase[0] <= ply < phase[1]):
            continue

        s = strengths(feats, w)

        for i, j in PAIRS:
            p = 1.0 / (1.0 + math.exp(-max(-60, min(60, (s[j] - s[i]) / temp))))
            p = min(max(p, 1e-6), 1 - 1e-6)
            y = outcome(final, i, j)
            total -= y * math.log(p) + (1 - y) * math.log(1 - p)
            n += 1

    return total, n


def loss(games, w, phase=None):
    t = c = 0

    for g in games:
        a, b = game_loss(g, w, phase)
        t += a
        c += b

    return t / c if c else float("nan")


def place_error(games, w, phase=None):
    """Mean |expected place - actual place| over players and samples (ties
    share the places between them)."""
    from foursight.placement import expected_places

    err = n = 0

    for _, final, samples in games:
        actual = [1 + sum(1 for j in range(4) if final[j] > final[i])
                  + 0.5 * sum(1 for j in range(4) if j != i and final[j] == final[i])
                  for i in range(4)]

        for ply, feats in samples:
            if phase and not (phase[0] <= ply < phase[1]):
                continue

            s = strengths(feats, w)
            exp = expected_places(dict(enumerate(s)), w["T"])

            for i in range(4):
                err += abs(exp[i] - actual[i])
                n += 1

    return err / n if n else float("nan")


STEPS = {"T": 3.0}


def fit(games, start, free):
    w = dict(start)
    step = {k: (3.0 if k == "T" else 0.4) for k in w}
    best = loss(games, w)

    for _ in range(80):
        moved = False

        for k in free:
            for d in (+1, -1):
                cand = dict(w)
                cand[k] += d * step[k]
                cand[k] = max(cand[k], 0.5 if k == "T" else 0.0)
                v = loss(games, cand)

                if v < best - 1e-9:
                    best, w, moved = v, cand, True

        if not moved:
            step = {k: s / 2 for k, s in step.items()}

            if step["material"] < 0.005:
                break

    return w, best


def show(w):
    return " ".join(f"{k}={w[k]:.2f}" for k in ["T"] + NAMES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games/game_*.txt")
    ap.add_argument("--test", default=None,
                    help="glob of a second game set to score the fits on")
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--first", type=int, default=24)
    ap.add_argument("--boots", type=int, default=100)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    games = collect(args.data, args.every, args.first)
    print(f"{len(games)} games, {sum(len(g[2]) for g in games)} positions")

    points_only = {**BOT, "T": 14.0, **{n: 0.0 for n in NAMES}}
    base3 = ("material", "develop", "check")
    sets = {
        "bot (mat1.0 temp14)": BOT,
        "points only": points_only,
    }

    # candidate fits: the three weights the old backtest fitted, then each
    # untuned term added on its own, then everything
    old_free = ["T", "material", "develop", "check"]
    fits = {
        "fit T+mat+dev+chk": (old_free, {**BOT}),
        "  + hanging": (old_free + ["hanging"], {**BOT, "hanging": 0.5}),
        "  + king cover": (old_free + ["cover"], {**BOT, "cover": 0.3}),
        "  + king pressure": (old_free + ["pressure"], {**BOT, "pressure": 0.3}),
        "  + mating": (old_free + ["mating"], {**BOT}),
        "fit everything": (["T"] + NAMES, {**BOT, "hanging": 0.5, "cover": 0.3,
                                           "pressure": 0.3}),
    }

    print("\nlog-loss on the same games the fit saw (lower is better)")
    fitted = {}

    for name, (free, start) in fits.items():
        w, v = fit(games, start, free)
        fitted[name] = w
        print(f"  {name:20s} {v:.4f}  {show(w)}")

    for name, w in sets.items():
        print(f"  {name:20s} {loss(games, w):.4f}  {show(w)}")

    # cross-validation by game
    rng = random.Random(1)
    order = list(range(len(games)))
    rng.shuffle(order)
    folds = [order[k::args.folds] for k in range(args.folds)]
    names = list(fits) + list(sets)
    idx_loss = {k: [0.0] * len(games) for k in names}
    idx_n = [0] * len(games)

    for fold in folds:
        train = [games[i] for i in range(len(games)) if i not in fold]
        ws = {}

        for name, (free, start) in fits.items():
            ws[name], _ = fit(train, start, free)

        ws.update(sets)

        for i in fold:
            for name in names:
                a, n = game_loss(games[i], ws[name])
                idx_loss[name][i] = a
                idx_n[i] = n

    def pooled(name, sel):
        return sum(idx_loss[name][i] for i in sel) / max(
            1, sum(idx_n[i] for i in sel))

    allg = list(range(len(games)))
    ref = "bot (mat1.0 temp14)"
    print(f"\n5-fold cross-validated log-loss, and difference vs the bot "
          f"(bootstrap over games, {args.boots}):")

    for name in names:
        diffs = []

        for _ in range(args.boots):
            sel = [rng.choice(allg) for _ in allg]
            diffs.append(pooled(name, sel) - pooled(ref, sel))

        diffs.sort()
        lo, hi = diffs[int(0.05 * len(diffs))], diffs[int(0.95 * len(diffs)) - 1]
        print(f"  {name:20s} {pooled(name, allg):.4f}  "
              f"diff {sum(diffs)/len(diffs):+.4f}  90% [{lo:+.4f}, {hi:+.4f}]")

    best = fitted["fit T+mat+dev+chk"]
    print("\nby game phase (ply):  loss  bot / fitted(T+mat+dev+chk) / points only"
          "    mean |expected - actual place|  bot / fitted")

    for lo_, hi_ in ((24, 80), (80, 160), (160, 260), (260, 10000)):
        ph = (lo_, hi_)
        print(f"  plies {lo_:4d}-{hi_:5d}  {loss(games, BOT, ph):.4f} /"
              f" {loss(games, best, ph):.4f} / {loss(games, points_only, ph):.4f}"
              f"      {place_error(games, BOT, ph):.3f} / {place_error(games, best, ph):.3f}")

    print("\ncalibration of the bot's settings (all pairs, all samples):"
          "  predicted P(j ahead of i) vs observed")
    bins = [[0.0, 0] for _ in range(10)]

    for _, final, samples in games:
        for ply, feats in samples:
            s = strengths(feats, BOT)

            for i, j in PAIRS:
                p = 1.0 / (1.0 + math.exp(-max(-60, min(60, (s[j] - s[i]) / BOT["T"]))))
                b = min(9, int(p * 10))
                bins[b][0] += outcome(final, i, j)
                bins[b][1] += 1

    for b, (obs, n) in enumerate(bins):
        if n:
            print(f"  predicted {b/10:.1f}-{(b+1)/10:.1f}: observed {obs/n:.3f}  (n={n})")

    if args.test:
        test = collect(args.test, args.every, args.first)
        print(f"\nsecond set: {len(test)} games, {sum(len(g[2]) for g in test)} positions"
              f"  (weights fitted on the first set)")

        for name, w in list(fitted.items()) + list(sets.items()):
            print(f"  {name:20s} {loss(test, w):.4f}")

        w2, v2 = fit(test, BOT, old_free)
        print(f"  refit on the second set: {v2:.4f}  {show(w2)}")


if __name__ == "__main__":
    main()
