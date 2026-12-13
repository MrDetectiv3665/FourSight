"""
How good is the move ordering?

For sampled positions, find the exact best root move (full-width search,
the root move plus one reply by each... see --depth), then report where
each ordering ranks that move. Rank 1 = the ordering puts it first.
Only meaningful for a search that looks at fewer than all moves; a
full-width search gives the same answer in any order.

    python tools/order_rank.py                  # 60 positions, 2 processes
    python tools/order_rank.py --positions 20 --depth 1

"exact best" is exact for the CURRENT hand-written evaluation.
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fidelity as F
from foursight import search as S
from foursight.pieces import PieceType

P = PieceType
OLD_CAPTURE = {P.PAWN: 100, P.KNIGHT: 300, P.BISHOP: 500, P.ROOK: 500,
               P.QUEEN: 900, P.DENOTED_QUEEN: 900, P.KING: 100000}


def legacy(game, move):
    """The ordering before this change: captures (MVV-LVA) + promotion."""
    score = S.PROMOTION_BONUS if move.promotion is not None else 0

    if move.captured_piece is not None:
        score += (11 * OLD_CAPTURE[move.captured_piece.type]
                  - OLD_CAPTURE[move.piece.type])

    return score


SCORERS = {
    "old (captures by material)": legacy,
    "new captures (points, promoted Q 400)":
        lambda g, m: S.move_order_score(g, m, thorough=False),
    "  + checks": lambda g, m: (
        S.move_order_score(g, m) + S.score_check(g, m)),
    "  + piece safety": lambda g, m: (
        S.move_order_score(g, m) + S.score_safety(g, m)),
    "  + checks + escape only": lambda g, m: (
        S.move_order_score(g, m) + S.score_check(g, m)
        + S.score_safety(g, m, escape=True, unsafe=False)),
    "  + checks + unsafe-square only": lambda g, m: (
        S.move_order_score(g, m) + S.score_check(g, m)
        + S.score_safety(g, m, escape=False, unsafe=True)),
    "  + checks + both safety terms":
        lambda g, m: S.move_order_score(g, m, thorough=True, safety=True),
}


def job(args):
    seed, plies, depth = args
    game = F.make_position(seed, plies)

    if game is None:
        return None

    values, _ = F.root_values(game, depth, {})
    best_key, best_val = F.pick(values)
    moves = F.ordered_moves(game)
    keys = [(m.from_square, m.to_square, m.promotion) for m in moves]
    out = {"n": len(moves), "best_is_capture":
           moves[keys.index(best_key)].captured_piece is not None,
           "ranks": {}, "seconds": {}}

    for name, scorer in SCORERS.items():
        t = time.perf_counter()
        scored = sorted(
            range(len(moves)),
            key=lambda i: (-scorer(game, moves[i]), keys[i]),
        )
        out["seconds"][name] = time.perf_counter() - t
        out["ranks"][name] = [keys[i] for i in scored].index(best_key) + 1

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=60)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args()

    plies = [8, 14, 20, 26, 32, 40]
    jobs = [(3000 + i, plies[i % 6], args.depth) for i in range(args.positions)]

    with Pool(args.procs) as pool:
        rows = [r for r in pool.map(job, jobs) if r]

    n = len(rows)
    print(f"{n} positions, avg {sum(r['n'] for r in rows) / n:.0f} legal moves; "
          f"exact-best is a capture in {sum(r['best_is_capture'] for r in rows) / n:.0%}")
    print(f"{'ordering':<40}{'median':>7}{'mean':>7}{'top3':>6}{'top5':>6}"
          f"{'top8':>6}{'ms/pos':>8}")

    for name in SCORERS:
        ranks = sorted(r["ranks"][name] for r in rows)
        ms = 1000 * sum(r["seconds"][name] for r in rows) / n
        print(f"{name:<40}{ranks[n // 2]:>7}{sum(ranks) / n:>7.1f}"
              + "".join(f"{sum(x <= k for x in ranks) / n:>6.0%}" for k in (3, 5, 8))
              + f"{ms:>8.1f}")


if __name__ == "__main__":
    main()
