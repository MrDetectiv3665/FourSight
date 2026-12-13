"""
Does 'mating potential' predict final places beyond the evaluation's terms?

Adds candidate features to tools/eval_backtest.py's machinery (pairwise
log-loss on positions sampled from finished games, 5-fold CV by game, a
bootstrap over games) and asks, for each, whether the cross-validated loss
beats the bot's own settings.

Features (per colour C, summed over the other live players O; units are
strength points once multiplied by the fitted weight):
  heavy   sum_O max(0, H_C - H_O) / 100          H = non-pawn, non-king material
  attack  sum_O max(0, A_C(O) - D_O) / 100       A = C's Q/R/B/N value, 1.0 within
                                                  6 squares of O's king (0.3 further);
                                                  D = O's own pieces within 2 squares
                                                  of its king (pawns 100, pieces at value)
  boxed   sum_O (8 - free king squares of O) / 8 * (C's heavy pieces within 4 of O's
                                                  king); free = on-board neighbours not held
                                                  by O's own pieces (attacks are NOT checked:
                                                  a crude proxy)

Final points include later mate bonuses, so this is the right target for a
'can mate everyone' feature; read as a direction on ~130 human games.
"""

import argparse
import glob
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_backtest as eb  # noqa: E402
from foursight.pieces import PieceType  # noqa: E402
from foursight.placement import PIECE_VALUES  # noqa: E402

HEAVY = (PieceType.KNIGHT, PieceType.BISHOP, PieceType.ROOK,
         PieceType.QUEEN, PieceType.DENOTED_QUEEN)
NEW = ("heavy", "attack", "boxed")


def extras(game):
    board = game.board
    playing = list(game.active_players)
    pieces = {c: [] for c in eb.COLORS}
    kings = {}

    for p in board._pieces.values():
        if p.zombie:
            continue

        r, c = board._name_to_coords(p.square)
        pieces[p.color].append((p.type, r, c))

        if p.type is PieceType.KING:
            kings[p.color] = (r, c)

    value = {c: sum(PIECE_VALUES[t] for t, _, _ in pieces[c] if t in HEAVY)
             for c in eb.COLORS}
    out = {c: [0.0, 0.0, 0.0] for c in eb.COLORS}

    for c in playing:
        for o in playing:
            if o is c or o not in kings:
                continue

            kr, kc = kings[o]
            out[c][0] += max(0, value[c] - value[o]) / 100.0
            att = sum(PIECE_VALUES[t] * (1.0 if max(abs(r - kr), abs(cc - kc)) <= 6 else 0.3)
                      for t, r, cc in pieces[c] if t in HEAVY)
            dfn = sum(PIECE_VALUES[t] for t, r, cc in pieces[o]
                      if t is not PieceType.KING
                      and max(abs(r - kr), abs(cc - kc)) <= 2)
            out[c][1] += max(0, att - dfn) / 100.0
            near = 0

            for t, r, cc in pieces[c]:
                if t in HEAVY and max(abs(r - kr), abs(cc - kc)) <= 4:
                    near += 1

            mine = {(r, cc) for t, r, cc in pieces[o]}
            occupied = {(r, cc) for pl in pieces.values() for _, r, cc in pl}
            free = 0

            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == dc == 0:
                        continue

                    s = (kr + dr, kc + dc)

                    if not (0 <= s[0] < 14 and 0 <= s[1] < 14):
                        continue

                    if s in mine or (s in occupied and s not in mine and False):
                        continue

                    free += 1

            out[c][2] += (8 - min(8, free)) / 8.0 * near

    return out


def collect(pattern, every, first):
    games = []

    for path in sorted(glob.glob(pattern)):
        text = open(path, encoding="utf-8").read()
        body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
        samples = []
        last = [0]

        def on_entry(number, entry, match):
            ply = match.ply

            if ply >= first and ply - last[0] >= every and match.game.active_players:
                last[0] = ply
                base = eb.features(match.game)
                ex = extras(match.game)
                feats = [base[i] + ex[c] for i, c in enumerate(eb.COLORS)]
                samples.append((ply, feats))

        try:
            match = eb.replay(body, on_entry=on_entry)
        except Exception as e:
            print("skipped", os.path.basename(path), e)
            continue

        games.append((os.path.basename(path), [match.points[c] for c in eb.COLORS], samples))

    return games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games/game_*.txt")
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--first", type=int, default=24)
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    eb.NAMES[:] = list(eb.NAMES) + [n for n in NEW if n not in eb.NAMES]
    bot = {**eb.BOT, **{n: 0.0 for n in NEW}}
    games = collect(args.data, args.every, args.first)
    print(f"{len(games)} games, {sum(len(g[2]) for g in games)} positions")
    old = ["T", "material", "develop", "check"]
    fits = {"bot (no new term)": None}

    for n in NEW:
        fits[f"fit {n}"] = old + [n]

    fits["fit all three"] = old + list(NEW)
    rng = random.Random(1)
    order = list(range(len(games)))
    rng.shuffle(order)
    folds = [order[k::args.folds] for k in range(args.folds)]
    held = {k: [0.0] * len(games) for k in fits}
    cnt = [0] * len(games)
    weights = {}

    for fold in folds:
        train = [games[i] for i in range(len(games)) if i not in fold]

        for name, free in fits.items():
            w = bot if free is None else eb.fit(train, bot, free)[0]
            weights.setdefault(name, []).append({k: round(w[k], 2) for k in free or []})

            for i in fold:
                a, c = eb.game_loss(games[i], w)
                held[name][i] = a
                cnt[i] = c

    def pooled(name, sel):
        return sum(held[name][i] for i in sel) / max(1, sum(cnt[i] for i in sel))

    allg = list(range(len(games)))
    print("\n5-fold held-out pairwise log-loss; difference vs the bot, bootstrap over games, 90% interval")

    for name in fits:
        diffs = []

        for _ in range(args.boots):
            sel = [rng.choice(allg) for _ in allg]
            diffs.append(pooled(name, sel) - pooled("bot (no new term)", sel))

        diffs.sort()
        lo, hi = diffs[int(0.05 * len(diffs))], diffs[int(0.95 * len(diffs)) - 1]
        print(f"  {name:20s} {pooled(name, allg):.4f}  diff {sum(diffs)/len(diffs):+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    print("\nweights fitted per fold:")

    for name, ws in weights.items():
        if name != "bot (no new term)":
            print(" ", name, ws)

    w, v = eb.fit(games, bot, old + list(NEW))
    print("\nall games, all three fitted:", eb.show(w), f"loss {v:.4f} (bot {eb.loss(games, bot):.4f})")


if __name__ == "__main__":
    main()
