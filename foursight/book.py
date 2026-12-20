"""
Opening preferences learned from strong players' games.

The four seats are the same position turned by 90 degrees, so a move of
any seat is first turned into the Red frame (canonical move). The book is
a count of how often the chosen player made each canonical (from, to)
move in the first rounds of his games. A search bot with the `book` spec
token adds a small bonus to those moves at the root while the opening
lasts (BOOK_PLIES), so ties and near-ties go the way strong players play
(Nf3 and Ni3 rather than knights to the edge files, the d/f/k pawns, the
queen out early). It never overrides a clear tactical difference: the
bonus is a few hundredths of a place.

    from foursight.book import Book
    book = Book.from_games(open("data/top_games.txt").read(), ["Luxeix"])
    book.bonus(color, move)             # 0.0 when the move is not in it

Build and inspect with  py tools/opening_book.py
"""

import json
import os
import re

from foursight.pieces import Color

SIZE = 14
ROTATIONS = {Color.RED: 0, Color.BLUE: 1, Color.YELLOW: 2, Color.GREEN: 3}
BOOK_PLIES = 40                 # about ten moves each
BONUS_PER_GAME = 0.03           # in places (the score scale of the search)
MAX_COUNT = 3
BONUS_OWN = 0.3                 # `book2`: places per unit of probability
OWN_HISTORY = 3                 # own earlier moves in the book2 key
OWN_MIN = 3                     # fewest games behind a key before it is used
BOOK2_MOVES = 4                 # own moves for which book2 acts
DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "top_games.txt",
)
_SQUARE = re.compile(r"^([a-n])(\d+)$")


def _to_xy(square):
    match = _SQUARE.match(square)
    return ord(match.group(1)) - 97, int(match.group(2)) - 1


def _to_square(x, y):
    return f"{chr(97 + x)}{y + 1}"


SOURCE_FOLDERS = ("games", "games_clock", "games_new")


def to_red_frame(color, square):
    """`square` of a piece of `color`, turned into the Red frame."""
    x, y = _to_xy(square)

    for _ in range(ROTATIONS[color]):
        x, y = SIZE - 1 - y, x          # one quarter turn back

    return _to_square(x, y)


def canonical(color, move):
    return (to_red_frame(color, move.from_square),
            to_red_frame(color, move.to_square))


class Book:
    def __init__(self, counts=None, own=None, opening=None):
        self.counts = dict(counts or {})
        # book2: canonical own earlier moves (up to OWN_HISTORY, most recent
        # last) -> {canonical move: games}
        self.own = {k: dict(v) for k, v in (own or {}).items()}
        # bookvary: (own move number, last k own moves) -> {canonical move:
        # games}; unlike `own` the move number is part of the key, so the
        # first move's table holds first moves only.
        self.opening = {k: dict(v) for k, v in (opening or {}).items()}

    def probability(self, color, move, own_history):
        """book2: how often strong players made `move` after the same own
        earlier moves, backing off to shorter histories (at least OWN_MIN
        games behind a key), then to all openings. 0 when never played."""
        m = canonical(color, move)
        hist = tuple(own_history)[-OWN_HISTORY:]

        for k in range(len(hist), -1, -1):
            counts = self.own.get(hist[len(hist) - k:] if k else ())

            if not counts:
                continue

            total = sum(counts.values())

            if total >= OWN_MIN or k == 0:
                return counts.get(m, 0) / total

        return 0.0

    def opening_probability(self, color, move, own_history):
        """How often strong players made `move` as their own move number
        len(own_history)+1, after the same own earlier moves: the whole
        earlier sequence when at least OWN_MIN games have it, else the
        last 2, last 1, and finally every game at that move number."""
        m = canonical(color, move)
        n = len(own_history)
        hist = tuple(own_history)

        for k in sorted({n, 2, 1, 0}, reverse=True):
            if k > n:
                continue

            counts = self.opening.get((n, hist[n - k:] if k else ()))

            if not counts:
                continue

            total = sum(counts.values())

            if total >= OWN_MIN or k == 0:
                return counts.get(m, 0) / total

        return 0.0

    def bonus_own(self, color, move, own_history):
        return BONUS_OWN * self.probability(color, move, own_history)

    def bonus(self, color, move):
        count = self.counts.get(canonical(color, move), 0)

        return BONUS_PER_GAME * min(count, MAX_COUNT)

    # ------------------------------------------------------------------

    @classmethod
    def from_games(cls, text, players, rounds=10, min_elo=None):
        """Count the canonical moves `players` made in the first `rounds`
        rounds of the games in `text` (game-record notation with
        [Red "name"] style headers, as pasted from the server)."""
        from foursight.replay import entries, parse_move
        from foursight.match import Match

        counts = {}
        own = {}
        opening = {}

        for game in re.split(r"(?=\[GameNr)", text):
            names = dict(re.findall(r'\[(Red|Blue|Yellow|Green) "([^"]*)"\]',
                                    game))
            lines = [l for l in game.split("\n") if l[:1].isdigit()]
            # a round per line (server paste) or a ply per line (the PGN4
            # tab: the round number repeats on four lines): keep the first
            # `rounds` rounds either way
            lines = [l for l in lines
                     if int(re.match(r"\d+", l).group()) <= rounds]
            elo = {c: int(v) for c, v in re.findall(
                r'\[(Red|Blue|Yellow|Green)Elo "(\d+)"\]', game)}
            wanted = {Color[c.upper()] for c, n in names.items()
                      if n in players
                      or (min_elo is not None and elo.get(c, 0) >= min_elo)}

            if not wanted or not lines:
                continue

            match = Match(walking_king_random=False)
            mine = {}

            for number, entry in enumerate(
                entries("\n".join(lines)), 1
            ):
                who = match.turn

                if entry in ("R", "S", "#"):
                    continue

                flagged = entry.endswith("T")
                resigned = entry.endswith("R")     # a move, then resigns
                token = entry[:-1] if flagged or resigned else entry

                if flagged:
                    match.flag(who)

                if not token:
                    continue

                move = parse_move(match, token)

                if who in wanted:
                    key = canonical(who, move)
                    counts[key] = counts.get(key, 0) + 1
                    prior = mine.setdefault(who, [])

                    for k in range(0, min(OWN_HISTORY, len(prior)) + 1):
                        hkey = tuple(prior[len(prior) - k:]) if k else ()
                        bucket = own.setdefault(hkey, {})
                        bucket[key] = bucket.get(key, 0) + 1

                    for k in sorted({len(prior), 2, 1, 0}):
                        if k > len(prior):
                            continue

                        okey = (len(prior), tuple(prior[len(prior) - k:]) if k else ())
                        obucket = opening.setdefault(okey, {})
                        obucket[key] = obucket.get(key, 0) + 1

                    prior.append(key)

                match.play(move)

                if resigned and not match.over:
                    match.resign(who)

        return cls(counts, own, opening)

    def to_json(self):
        return json.dumps({f"{a}-{b}": n for (a, b), n in
                           sorted(self.counts.items())}, indent=1)

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)

        return cls({tuple(k.split("-")): n for k, n in data.items()})

    @classmethod
    def default(cls, players=("Luxeix",), min_elo=2500):
        """The book of data/top_games.txt and data/games/*.txt: the moves
        of `players` plus every player listed at min_elo or more."""
        import glob

        folder = os.path.dirname(DEFAULT_PATH)
        paths = [DEFAULT_PATH]

        for sub in SOURCE_FOLDERS:
            paths += sorted(glob.glob(os.path.join(folder, sub, "*.txt"))
                            + glob.glob(os.path.join(folder, sub, "*.pgn")))

        book = cls()
        seen = set()

        for path in paths:
            if not os.path.exists(path):
                continue

            with open(path, encoding="utf-8") as f:
                text = f.read()

            # one game, however many folders carry it (data/games and
            # data/games_new overlap; so do two players' archives)
            ids = set(re.findall(r"game/(\d{5,})", text))

            if path != DEFAULT_PATH and ids and ids <= seen:
                continue

            seen |= ids
            part = cls.from_games(text, set(players), min_elo=min_elo)

            for key, n in part.counts.items():
                book.counts[key] = book.counts.get(key, 0) + n

            for hkey, bucket in part.own.items():
                into = book.own.setdefault(hkey, {})

                for key, n in bucket.items():
                    into[key] = into.get(key, 0) + n

            for okey, bucket in part.opening.items():
                into = book.opening.setdefault(okey, {})

                for key, n in bucket.items():
                    into[key] = into.get(key, 0) + n

        return book