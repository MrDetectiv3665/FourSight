"""
Count opening blunders: moves that leave the moved piece hanging.

    py tools/opening_audit.py --players placement:1,placement:2,search:1,normal
    py tools/opening_audit.py --games 10 --plies 16

A move is a blunder when, after it, an opponent attacks the moved piece,
either nothing defends it or the cheapest attacker is worth less than
the piece, and the piece is worth more than what the move captured (a
static check, not a full exchange). Each bot plays all
four seats against copies of itself; the first --plies plies are audited.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foursight.arena import Decision, play_game  # noqa: E402
from foursight.attacks import attacked_squares  # noqa: E402
from foursight.pieces import Color, PieceType as P  # noqa: E402
from play import make_factory  # noqa: E402

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)
VALUE = {P.PAWN: 1, P.KNIGHT: 3, P.BISHOP: 3, P.ROOK: 5, P.QUEEN: 9,
         P.DENOTED_QUEEN: 1, P.KING: 99}


def is_blunder(game, move):
    """Is the piece that just made `move` hanging afterwards?"""
    board = game.board
    mover = move.piece.color
    game.make_move(move)

    try:
        piece = move.piece

        if piece.type is P.KING:
            return False

        attackers, defenders = [], 0

        for other in board.pieces():
            if other.zombie or other is piece:
                continue

            if piece.square in attacked_squares(board, other):
                if other.color == mover:
                    defenders += 1
                else:
                    attackers.append(VALUE[other.type])

        if not attackers:
            return False

        hanging = defenders == 0 or min(attackers) < VALUE[piece.type]
        won = VALUE[move.captured_piece.type] if (
            move.captured_piece is not None and not move.captured_piece.zombie
        ) else 0

        return hanging and VALUE[piece.type] > won
    finally:
        game.undo_move()


class Audited:
    def __init__(self, inner, tally, plies):
        self.inner, self.tally, self.plies = inner, tally, plies
        self.name = getattr(inner, "name", "bot")

    def choose(self, match, info):
        decision = self.inner.choose(match, info)

        if match.ply < self.plies and not isinstance(decision.action, str):
            self.tally["moves"] += 1
            self.tally["blunders"] += is_blunder(match.game, decision.action)

        return decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", default="random,greedy,search:1,search:2,"
                    "placement:1,placement:2,normal")
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--plies", type=int, default=16)
    args = ap.parse_args()

    for spec in args.players.split(","):
        factory = make_factory(spec)
        tally = {"moves": 0, "blunders": 0}

        for g in range(args.games):
            players = {
                c: Audited(factory(g * 10 + i), tally, args.plies)
                for i, c in enumerate(SEATS)
            }
            play_game(players, None, max_plies=args.plies)

        rate = tally["blunders"] / max(tally["moves"], 1)
        print(f"{spec:14s} moves {tally['moves']:4d}  hanging "
              f"{tally['blunders']:3d}  ({rate:.0%})")


if __name__ == "__main__":
    main()
