"""
Show the opening book built from the strong-player games, and what a bot
plays from the start position in each seat (with and without the book).

    py tools/opening_book.py                       # the book, most common first
    py tools/opening_book.py --players Luxeix,Other
    py tools/opening_book.py --bot placement:auto:mt0.5

Add games to data/top_games.txt (pasted from the server, with the
[Red "..."] headers) and re-run. Only the first 10 rounds of each game
are used.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.book import DEFAULT_PATH, Book, canonical  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.pieces import Color  # noqa: E402


LETTER = {'KNIGHT': 'N', 'BISHOP': 'B', 'ROOK': 'R', 'QUEEN': 'Q',
          'KING': 'K'}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--players", default="Luxeix")
    ap.add_argument("--bot", default="")
    args = ap.parse_args()

    with open(DEFAULT_PATH, encoding="utf-8") as f:
        book = Book.from_games(f.read(), set(args.players.split(",")))

    print(f"{len(book.counts)} moves (Red frame):")

    for (a, b), n in sorted(book.counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {a}-{b}  x{n}")

    if args.bot:
        print("\nOpening moves, each seat's first 3 moves (self-play):")

        for spec in (args.bot, args.bot + ":book"):
            match = Match(walking_king_random=False)
            bots = {c: make_factory(spec)(1)
                    for c in (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)}
            seen = {c: [] for c in bots}

            while match.ply < 12 and not match.over:
                color = match.turn
                move = bots[color].choose(match, None).action
                seen[color].append(f"{LETTER.get(move.piece.type.name, '')}"
                                   f"{move.from_square}-{move.to_square}")
                match.play(move)

            print(f"  {spec}")

            for color, moves in seen.items():
                print(f"    {color.name:<7}" + "  ".join(moves))


if __name__ == "__main__":
    main()
