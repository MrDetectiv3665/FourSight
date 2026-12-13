"""Spec `legalx`: exchange_loss counting only legal captures, Python against
the native library, over positions of real games (every STRIDE plies), every
piece on the board; also how many exchange_loss values the flag changes.

    py tools/native_check_legalx.py --games 20 --stride 3
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foursight import native  # noqa: E402
from foursight.blunders import exchange_loss  # noqa: E402
from native_check_m1 import as_search_game, replay_n  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=20)
ap.add_argument("--stride", type=int, default=3)
args = ap.parse_args()
files = sorted(glob.glob("data/games/game_*.txt"))[:args.games]
checked = bad = changed = 0
kinds = {}

for f in files:
    for ply, total, match in replay_n(f):
        if ply % args.stride or match.over or match.walking:
            continue

        game = as_search_game(match)
        game.legal_exchange = True
        ng = native.NativeGame(game)
        ng.sync(game)

        for piece in list(game.board.pieces()):
            if piece.zombie or piece.type.name == "KING":
                continue

            game.legal_exchange = True
            py = exchange_loss(game, piece.square, piece, piece.color)
            game.legal_exchange = False
            old = exchange_loss(game, piece.square, piece, piece.color)
            game.legal_exchange = True
            rs = ng.exchange_loss(piece.square)
            checked += 1

            if py != old:
                changed += 1

            if py != rs:
                bad += 1
                kinds[(py, rs)] = kinds.get((py, rs), 0) + 1

                if bad <= 5:
                    print("MISMATCH", f, ply, piece.square, piece.type.name,
                          "py", py, "native", rs, "old", old)

        ng.close()

print(f"{checked} pieces checked, {bad} mismatches, {changed} values changed "
      f"by the flag ({100.0 * changed / max(checked, 1):.2f}%)")
