"""
How often do the bots make an obvious blunder (blunders.is_obvious_blunder:
a piece placed where it is simply lost) or allow a checkmate in one?

    py tools/blunder_rate.py vulture,minimax,snowball,hunter --games 4

Plays games between the given four bots and, for each move, checks it with
the static filter, counting only the moves where a non-blundering move
existed. Prints one line per bot.
"""

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.blunders import is_obvious_blunder  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match, TURN_ORDER, move_key  # noqa: E402
from foursight.rules import generate_all_legal_moves, is_in_check  # noqa: E402


def allows_mate(match, move):
    """After `move`, can an opponent reply by mating the mover?"""
    game = match.game
    mover = move.piece.color
    game.make_move(move)

    try:
        for color in game.active_players:
            if color == mover:
                continue

            for reply in generate_all_legal_moves(game, color):
                game.make_move(reply)

                try:
                    if is_in_check(game.board, mover) and not \
                            generate_all_legal_moves(game, mover):
                        return True
                finally:
                    game.undo_move()

        return False
    finally:
        game.undo_move()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bots")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--mates", action="store_true",
                    help="also count moves that allow a mate in one (slow)")
    args = ap.parse_args()
    specs = args.bots.split(",")
    moves, blunders, mates = Counter(), Counter(), Counter()

    for g in range(args.games):
        order = specs[g % 4:] + specs[:g % 4]
        players = {c: make_factory(s)(g * 10 + i)
                   for i, (c, s) in enumerate(zip(TURN_ORDER, order))}
        names = dict(zip(TURN_ORDER, order))
        match = Match()

        while not match.over and match.ply < args.max_plies:
            color = match.turn
            decision = players[color].choose(match, None)

            if isinstance(decision.action, str):
                break

            move = decision.action
            game = match.game
            name = names[color]
            moves[name] += 1
            legal = match.legal_moves()

            game.make_move(move)
            bad = is_obvious_blunder(game, move)
            game.undo_move()

            if bad and any(
                not _blunder(game, m) for m in legal if m is not move
            ):
                blunders[name] += 1

            if args.mates and allows_mate(match, move) and any(
                not allows_mate(match, m) for m in legal if m is not move
            ):
                mates[name] += 1

            match.play(move)

    for name in specs:
        n = moves[name] or 1
        print(f"{name:10s} moves {moves[name]:4d}  blunders {blunders[name]:3d}"
              f" ({blunders[name] / n:.1%})  allowed mate-in-1 {mates[name]}")


def _blunder(game, move):
    game.make_move(move)

    try:
        return is_obvious_blunder(game, move)
    finally:
        game.undo_move()


if __name__ == "__main__":
    main()
