"""
Tune the weights of the tiered move ordering (foursight/ordering.py).

  1. Collect: play games between assorted bots, stop at random plies, and for
     each position find the best root move with a full-width search
     (placement evaluation, depth 2 + capture resolution, no pruning). Store
     the position's moves with their ordering features.

         py tools/tune_ordering.py collect --positions 80 --out ordering_data.pkl

  2. Tune: change the weights one at a time (coordinate descent) to put the
     best move as early as possible; the objective is the mean of
     log(rank of the best move) plus a penalty when it is not in the first
     8 (the default beam). The first 70% of positions fit the weights, the
     last 30% check them.

         py tools/tune_ordering.py tune --data ordering_data.pkl

     It prints the metrics before and after and the weights as Python code
     (paste into DEFAULT_WEIGHTS of foursight/ordering.py).

"Best" is best for the current evaluation and a depth-2 search, so this
tunes the ordering to feed that search; it says nothing about the evaluation.
"""

import argparse
import copy
import math
import os
import pickle
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import SearchPlayer  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match, move_key  # noqa: E402
from foursight.ordering import DEFAULT_WEIGHTS, combine, move_features  # noqa: E402
from foursight.pieces import Color  # noqa: E402

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)
BOTS = ["vulture", "snowball", "minimax", "hunter", "revenant", "meddler",
        "greedy", "random", "pos", "center", "expand", "strat"]
BEAM = 8


# ---------------------------------------------------------------
# collecting
# ---------------------------------------------------------------

def collect_one(args):
    seed, depth, qdepth = args
    rng = random.Random(seed)
    specs = rng.sample(BOTS, 4)
    players = {
        c: make_factory(s)(seed * 10 + i)
        for i, (c, s) in enumerate(zip(SEATS, specs))
    }
    stop = rng.randint(6, 110)
    match = Match()

    while not match.over and match.ply < stop:
        action = players[match.turn].choose(match, None).action

        if isinstance(action, str):       # a claim or resignation: not a move
            return None

        match.play(action)

    if match.over or len(match.legal_moves()) < 6:
        return None

    reference = SearchPlayer(depth, seed, evaluator="placement",
                             qdepth=qdepth, prune=False, tiered=False,
                             mate_seconds=0)
    reference._prepare(match)
    game = match.game
    moves = sorted(match.legal_moves(), key=move_key)
    scores = reference._score_root(game, moves, depth)
    top = max(scores)
    best = [s >= top - 1e-9 for s in scores]

    if all(best):
        return None                   # nothing to learn: every move is as good

    features = [move_features(game, m) for m in moves]

    return {"seed": seed, "ply": match.ply, "specs": specs,
            "features": features, "best": best}


def collect(args):
    jobs = [(args.seed + i, args.depth, args.qdepth)
            for i in range(args.positions * 2)]
    rows = []
    started = time.time()

    with Pool(args.processes) as pool:
        for row in pool.imap_unordered(collect_one, jobs):
            if row is not None:
                rows.append(row)

                if len(rows) % 10 == 0:
                    print(f"{len(rows)} positions, "
                          f"{time.time() - started:.0f}s", flush=True)

            if len(rows) >= args.positions:
                pool.terminate()
                break

    rows.sort(key=lambda r: r["seed"])

    with open(args.out, "wb") as f:
        pickle.dump(rows, f)

    print(f"saved {len(rows)} positions to {args.out}")


# ---------------------------------------------------------------
# measuring and tuning
# ---------------------------------------------------------------

def rank_of_best(row, weights):
    scores = [combine(f, weights) for f in row["features"]]
    best_rank = None

    for i, is_best in enumerate(row["best"]):
        if not is_best:
            continue

        higher = sum(1 for s in scores if s > scores[i])
        tied = sum(1 for j, s in enumerate(scores) if s == scores[i] and j != i)
        rank = 1 + higher + tied / 2

        if best_rank is None or rank < best_rank:
            best_rank = rank

    return best_rank


def metrics(rows, weights):
    ranks = [rank_of_best(r, weights) for r in rows]
    n = len(ranks)

    return {
        "n": n,
        "top1": sum(1 for r in ranks if r <= 1.5) / n,
        "top3": sum(1 for r in ranks if r <= 3) / n,
        "top8": sum(1 for r in ranks if r <= BEAM) / n,
        "mean_rank": sum(ranks) / n,
        "objective": sum(math.log(r) for r in ranks) / n
        + 0.5 * sum(1 for r in ranks if r > BEAM) / n,
    }


def parameters(weights):
    """[(path, kind)]: kind 'mul' for big numbers, 'add' with a step."""
    out = []

    for key, value in weights["tiers"].items():
        out.append((("tiers", key), "mul"))

    for group in ("centre", "mobility"):
        for kind in weights[group]:
            out.append(((group, kind), 0.5 if group == "mobility" else 1))

    for key in ("castle", "king_move"):
        out.append(((key,), 3))

    for key in ("threat_scale", "escape_scale", "capture_gain_scale",
                "capture_piece_scale", "capture_loss_scale"):
        out.append(((key,), "mul"))

    return out


def get(weights, path):
    for key in path:
        weights = weights[key]

    return weights


def put(weights, path, value):
    for key in path[:-1]:
        weights = weights[key]

    weights[path[-1]] = value


def candidates(value, kind):
    if kind == "mul":
        return [value * 0.5, value * 2, value * 0.8, value * 1.25]

    return [value - kind, value + kind, value - 2 * kind, value + 2 * kind]


def tune(args):
    with open(args.data, "rb") as f:
        rows = pickle.load(f)

    cut = int(len(rows) * 0.7)
    train, test = rows[:cut], rows[cut:]
    weights = copy.deepcopy(DEFAULT_WEIGHTS)
    start = copy.deepcopy(weights)
    best = metrics(train, weights)["objective"]

    print(f"{len(train)} positions to fit, {len(test)} to check")

    for sweep in range(args.sweeps):
        improved = False

        for path, kind in parameters(weights):
            current = get(weights, path)

            for candidate in candidates(current, kind):
                put(weights, path, candidate)
                score = metrics(train, weights)["objective"]

                if score < best - 1e-9:
                    best, current, improved = score, candidate, True

            put(weights, path, current)

        print(f"sweep {sweep + 1}: objective {best:.4f}", flush=True)

        if not improved:
            break

    for label, data in (("train", train), ("test", test)):
        for name, w in (("default", start), ("tuned", weights)):
            m = metrics(data, w)
            print(f"{label:5s} {name:8s} top1 {m['top1']:.0%} top3 "
                  f"{m['top3']:.0%} top8 {m['top8']:.0%} "
                  f"mean rank {m['mean_rank']:.2f} objective "
                  f"{m['objective']:.3f}")

    print("\nDEFAULT_WEIGHTS =", format_weights(weights))


def format_weights(weights):
    def number(v):
        return repr(round(v, 3)) if isinstance(v, float) else repr(v)

    lines = ["{"]

    for key, value in weights.items():
        if isinstance(value, dict):
            inner = ", ".join(
                f"{(k.name if hasattr(k, 'name') else k)!r}: {number(v)}"
                if not hasattr(k, "name") else f"PieceType.{k.name}: {number(v)}"
                for k, v in value.items()
            )
            lines.append(f"    {key!r}: {{{inner}}},")
        else:
            lines.append(f"    {key!r}: {number(value)},")

    lines.append("}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--positions", type=int, default=80)
    c.add_argument("--out", default="ordering_data.pkl")
    c.add_argument("--seed", type=int, default=1000)
    c.add_argument("--depth", type=int, default=2)
    c.add_argument("--qdepth", type=int, default=2)
    c.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    t = sub.add_parser("tune")
    t.add_argument("--data", default="ordering_data.pkl")
    t.add_argument("--sweeps", type=int, default=6)
    args = parser.parse_args()

    if args.command == "collect":
        collect(args)
    else:
        tune(args)


if __name__ == "__main__":
    main()
