"""
Search-fidelity harness.

Question answered: when a faster, approximate search replaces the exact
max^n search, how often does it pick a different move, and how much
worse is that move *according to the exact search*?

For each sampled position:
    1. Search exactly (full width) to depth D below the root, getting
       the exact value of EVERY root move.
    2. Search again with a width limit (only the top-k moves by the
       engine's own move ordering are searched at chosen plies).
    3. Compare.

Reported per variant, over all positions:
    same move   how often it picks the exact search's move
    zero regret how often the move it picks is exactly as good, by the
                exact search's numbers (covers ties)
    mean regret average loss, in evaluation points, for the player to
                move (0 = no loss). Also the worst case.
    nodes       nodes searched relative to the exact search

IMPORTANT LIMITS
    - "Exact" means exact for the CURRENT evaluation at depth D. This
      measures approximation error only. It cannot show that a deeper
      approximate search beats a shallower exact one at equal time;
      that needs games between the versions (an arena).
    - The evaluation is the current hand-written one. Re-run this when
      it is replaced by expected placement.

Run from the project root:
    python tools/fidelity.py            # default: depth 3, 2 processes
    python tools/fidelity.py --depth 2 --positions 40
"""

import argparse
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from foursight.evaluation import evaluate_all_players
from foursight.game import Game
from foursight.rules import generate_all_legal_moves
from foursight.search import move_order_score, order_moves
from foursight.zobrist import compute_hash


# Width limits by ply below the root. {2: 6} = at plies 1 and 3+ look at
# every move, at ply 2 look only at the 6 best-ordered. Missing = all.
VARIANTS = {
    "exact":          {},
    "ply2 top-8":     {2: 8},
    "ply2 top-5":     {2: 5},
    "ply1 10, ply2 6": {1: 10, 2: 6},
    "ply1 6, ply2 4": {1: 6, 2: 4},
}


class Stats:
    def __init__(self):
        self.nodes = 0


def ordered_moves(game):
    moves = generate_all_legal_moves(game, game.turn)
    order_moves(game, moves)
    return moves


def maxn(game, depth, ply, widths, stats):
    """Max^n below the root: same rules as foursight.search.search,
    no transposition table, optional width limit per ply."""
    stats.nodes += 1

    if depth == 0:
        return evaluate_all_players(game)

    moves = ordered_moves(game)

    if not moves:
        return evaluate_all_players(game)

    limit = widths.get(ply)
    if limit is not None:
        moves = moves[:limit]

    mover = game.turn
    best, best_score = None, float("-inf")

    for move in moves:
        game.make_move(move)
        game.next_turn()
        position = maxn(game, depth - 1, ply + 1, widths, stats)
        game.undo_move()

        score = position.players[mover].total()
        if score > best_score:
            best, best_score = position, score

    return best


def root_values(game, depth, widths):
    """[(move_key, value for the mover)] for every root move + node count.
    The root is always searched at full width."""
    stats = Stats()
    mover = game.turn
    out = []

    for move in ordered_moves(game):
        game.make_move(move)
        game.next_turn()
        position = maxn(game, depth, 1, widths, stats)
        game.undo_move()

        out.append(
            ((move.from_square, move.to_square, move.promotion),
             position.players[mover].total())
        )

    return out, stats.nodes


def pick(values):
    """Same tie rule as the engine: first strictly-best move wins."""
    best_key, best_val = None, float("-inf")
    for key, val in values:
        if val > best_val:
            best_key, best_val = key, val
    return best_key, best_val


def make_position(seed, plies):
    rng = random.Random(seed)
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)

    for _ in range(plies):
        moves = generate_all_legal_moves(game, game.turn)
        if not moves:
            return None
        game.make_move(rng.choice(moves))
        game.next_turn()

    if len(generate_all_legal_moves(game, game.turn)) < 2:
        return None

    return game


def analyse(job):
    seed, plies, depth = job
    game = make_position(seed, plies)

    if game is None:
        return None

    exact_vals, exact_nodes = root_values(game, depth, {})
    exact_key, exact_best = pick(exact_vals)
    exact_by_move = dict(exact_vals)

    result = {
        "seed": seed, "plies": plies,
        "root_moves": len(exact_vals),
        "exact_nodes": exact_nodes,
        "variants": {},
    }

    for name, widths in VARIANTS.items():
        if name == "exact":
            continue

        vals, nodes = root_values(game, depth, widths)
        key, _ = pick(vals)

        result["variants"][name] = {
            "same": key == exact_key,
            "regret": exact_best - exact_by_move[key],
            "nodes": nodes,
        }

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3,
                    help="plies searched below each root move")
    ap.add_argument("--positions", type=int, default=24)
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args()

    ply_choices = [8, 14, 20, 26, 32, 40]
    jobs = [
        (1000 + i, ply_choices[i % len(ply_choices)], args.depth)
        for i in range(args.positions)
    ]

    t0 = time.perf_counter()
    with Pool(args.procs) as pool:
        results = [r for r in pool.imap_unordered(analyse, jobs) if r]

    n = len(results)
    avg_moves = sum(r["root_moves"] for r in results) / n
    exact_total = sum(r["exact_nodes"] for r in results)

    print(f"{n} positions, depth {args.depth} below each root move, "
          f"avg {avg_moves:.0f} root moves, {time.perf_counter()-t0:.0f}s")
    print(f"exact search: {exact_total/n:,.0f} nodes per position\n")
    print(f"{'variant':<18}{'same move':>11}{'zero regret':>13}"
          f"{'mean regret':>13}{'worst':>9}{'nodes':>9}")

    for name in VARIANTS:
        if name == "exact":
            continue
        rows = [r["variants"][name] for r in results]
        same = sum(x["same"] for x in rows) / n
        zero = sum(x["regret"] == 0 for x in rows) / n
        mean = sum(x["regret"] for x in rows) / n
        worst = max(x["regret"] for x in rows)
        nodes = sum(x["nodes"] for x in rows) / exact_total
        print(f"{name:<18}{same:>10.0%}{zero:>13.0%}"
              f"{mean:>13.1f}{worst:>9.0f}{nodes:>8.0%}")


if __name__ == "__main__":
    main()
