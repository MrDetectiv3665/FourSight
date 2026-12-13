"""
How much does an engine option change the move it plays?

For sampled positions from data/games, search with a baseline and with each
option (fixed depth, all root moves scored) and report, per option:

  change rate   positions where the option's best moves share nothing with
                the baseline's best moves (so a different tie-break is not
                counted as a change)
  where         the changed positions by kind: a piece already attacked
                (exposed >= 3 before), king in check, opening, later
  effect        material left attacked after each move, and how far the
                baseline's own score rates the option's move

    python tools/option_sensitivity.py                 # 150 positions
    python tools/option_sensitivity.py --positions 60 --depth 2
    python tools/option_sensitivity.py --options saveall,chkext

Changed positions are written to --out (json) to look at by hand. This says
whether an option can matter; only an A/B says whether it helps.
"""

import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tactic_suite as ts  # noqa: E402
from foursight.arena import SearchPlayer  # noqa: E402
from foursight.replay import entries  # noqa: E402
from foursight.rules import is_in_check  # noqa: E402

OPTIONS = {
    "saveall": dict(savethreat=True),
    "chkext": dict(chkext=2),
    "qevade": dict(qevade=True),
    "coopmate": dict(coopmate=True),
}


def make(depth, **flags):
    bot = SearchPlayer(depth, 1, evaluator="placement", qdepth=2,
                       quick_q=True, prune=True, tiered=True, beam=8,
                       qsee=True, **flags)
    bot.SAVE_MAX_DEPTH = 9
    return bot


def sample_positions(n, seed):
    rng = random.Random(seed)
    files = sorted(glob.glob(os.path.join(ts.HERE, "data", "games", "*.txt")))
    rng.shuffle(files)
    out = []

    for path in files:
        text = open(path, encoding="utf-8").read()
        ents = entries("\n".join(
            l for l in text.splitlines() if l[:1].isdigit()))

        if len(ents) < 30:
            continue

        for _ in range(2):
            i = rng.randrange(8, len(ents) - 1)

            if ents[i] in ("R", "S", "#") or ents[i][-1:] in ("T", "R"):
                continue

            out.append((os.path.basename(path), ents, i))

        if len(out) >= n:
            break

    return out[:n]


def root_scores(bot, m, moves, depth):
    bot._prepare(m)
    sc = bot._root_scores(m.game, moves, depth)
    best = max(sc)
    return sc, {i for i, s in enumerate(sc) if s >= best - 1e-9}


def kind_of(m, exposed_before, idx):
    me = m.turn

    if is_in_check(m.game.board, me):
        return "in check"

    if exposed_before >= 3:
        return "piece attacked"

    return "opening (<30)" if idx < 30 else "later"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", type=int, default=150)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--options", default=",".join(OPTIONS))
    ap.add_argument("--out", default="option_sensitivity.json")
    args = ap.parse_args()

    names = [o for o in args.options.split(",") if o]
    base = make(args.depth)
    bots = {o: make(args.depth, **OPTIONS[o]) for o in names}
    stats = {o: {"changed": 0, "kinds": {}, "exp_base": 0, "exp_opt": 0,
                 "less": 0, "more": 0, "diff": 0.0, "rows": []}
             for o in names}
    total = 0

    for n, (game, ents, idx) in enumerate(sample_positions(args.positions,
                                                           args.seed)):
        try:
            m = ts.prefix(ents, idx)
        except Exception:
            continue

        if m.over or m.turn in m.walking:
            continue

        moves = sorted(m.legal_moves(), key=lambda x: tuple(ts.key_of(x)))

        if len(moves) < 2:
            continue

        total += 1
        me = m.turn
        exp_before = ts.exposed_loss(m.game, me)
        bsc, btop = root_scores(base, m, moves, args.depth)
        bpick = min(btop)

        for o in names:
            osc, otop = root_scores(bots[o], m, moves, args.depth)

            if otop & btop:
                continue

            opick = min(otop)
            s = stats[o]
            s["changed"] += 1
            kind = kind_of(m, exp_before, idx)
            s["kinds"][kind] = s["kinds"].get(kind, 0) + 1

            def after(mv):
                k = ts.prefix(ents, idx)
                k.play(mv)
                return ts.exposed_loss(k.game, me)

            eb, eo = after(moves[bpick]), after(moves[opick])
            s["exp_base"] += eb
            s["exp_opt"] += eo
            s["less"] += eo < eb
            s["more"] += eo > eb
            s["diff"] += max(bsc) - bsc[opick]
            s["rows"].append({
                "game": game, "index": idx, "kind": kind,
                "base": [moves[bpick].from_square, moves[bpick].to_square],
                "option": [moves[opick].from_square, moves[opick].to_square],
                "exposed_before": exp_before, "exposed_base": eb,
                "exposed_option": eo,
                "base_score_gap": round(max(bsc) - bsc[opick], 4),
            })

        if (n + 1) % 25 == 0:
            print(f"  {n + 1} positions...", flush=True)

    print(f"\n{total} positions, depth {args.depth}\n")

    for o in names:
        s = stats[o]
        c = s["changed"]
        print(f"{o}: changes the move in {c}/{total} = {100 * c / total:.1f}%")

        if c:
            kinds = ", ".join(f"{k} {v}" for k, v in sorted(s["kinds"].items()))
            print(f"   where: {kinds}")
            print(f"   material left attacked, mean: baseline "
                  f"{s['exp_base'] / c:.2f}  option {s['exp_opt'] / c:.2f}"
                  f"   (option leaves less in {s['less']}, more in {s['more']})")
            print(f"   baseline's own score rates the option's move "
                  f"{s['diff'] / c:.3f} places worse on average")

    json.dump({o: stats[o]["rows"] for o in names}, open(args.out, "w"),
              indent=1)
    print(f"\nchanged positions: {args.out}")


if __name__ == "__main__":
    main()
