"""
How much does capture resolution cost, and does it change the move?

    python tools/search_cost.py                # 12 positions, depths 1 and 2
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fidelity as F
from foursight.match import Match
from foursight.arena import SearchPlayer

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--depths", default="1,2")
ap.add_argument("--qs", default="0,2,4")
ap.add_argument("--positions", type=int, default=6)
args = ap.parse_args()
DEPTHS = [int(x) for x in args.depths.split(",")]
QS = [int(x) for x in args.qs.split(",")]
POSITIONS = args.positions

rows = []

for depth in DEPTHS:
    for q in QS:
        t = time.perf_counter()
        moves = []
        nodes = 0

        for seed in range(POSITIONS):
            game = F.make_position(7000 + seed, 8 + 4 * (seed % 6))

            if game is None:
                continue

            match = Match(game)
            player = SearchPlayer(depth, 0, evaluator="placement", qdepth=q)
            move = player.choose(match, None).action
            moves.append((move.from_square, move.to_square))
            nodes += game.search_stats.nodes

        rows.append((depth, q, time.perf_counter() - t, nodes, moves))

print(f"{'depth':>5}{'q':>3}{'seconds':>9}{'nodes':>9}   same move as q=0")
base = {}

for depth, q, sec, nodes, moves in rows:
    if q == 0:
        base[depth] = moves

    same = sum(a == b for a, b in zip(moves, base[depth]))
    print(f"{depth:>5}{q:>3}{sec:>9.1f}{nodes:>9}   {same}/{len(moves)}")
