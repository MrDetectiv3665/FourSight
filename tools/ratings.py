"""
Show the Glicko ratings.   py tools/ratings.py [ratings.json] [--top N]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.ratings import RatingBook  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="ratings.json")
    parser.add_argument("--top", type=int, default=0)
    args = parser.parse_args()

    book = RatingBook.load(args.file)

    if not book.entries:
        raise SystemExit(f"no ratings in {args.file}")

    lines = book.format_leaderboard().splitlines()
    print("\n".join(lines[: args.top + 1] if args.top else lines))


if __name__ == "__main__":
    main()
