"""
Glicko ratings for the bots (and people) that play in the arena.

    book = RatingBook.load("ratings.json")         # new bots start at 1500, RD 120
    book.record_game({"vulture": 1, "snowball": 2.5, "minimax": 2.5,
                      "placement:auto": 4})         # name -> place
    book.save()
    for row in book.leaderboard(): ...

Glicko-1 (Glickman, 1999). A four-player game is treated as the pairwise
results of everyone against everyone else: each player gets 1 for every
opponent placed below, 0.5 for a shared place and 0 for placed above. All
four ratings are updated from the ratings the players had before the game.

RD (rating deviation) is how uncertain a rating is. Every new entry starts
at 1500 with RD 120 and each game lowers it (never below `rd_floor`). With
`rd_growth_per_day` above 0 it creeps back up over the days a bot does not
play, as in Glicko; by default it does not.
"""

import json
import math
import os
import time
from dataclasses import dataclass

START_RATING = 1500.0
START_RD = 120.0
RD_FLOOR = 30.0
RD_MAX = 350.0

_Q = math.log(10) / 400


def _g(rd):
    return 1.0 / math.sqrt(1.0 + 3.0 * _Q * _Q * rd * rd / (math.pi ** 2))


def _expected(rating, other_rating, other_rd):
    return 1.0 / (1.0 + 10 ** (-_g(other_rd) * (rating - other_rating) / 400))


def glicko_update(rating, rd, results):
    """
    One Glicko rating period. `results` is a list of
    (opponent rating, opponent rd, score) with score 1, 0.5 or 0.
    Returns (new rating, new rd). No results: unchanged.
    """
    if not results:
        return rating, rd

    d_inverse = 0.0
    total = 0.0

    for other_rating, other_rd, score in results:
        g = _g(other_rd)
        e = _expected(rating, other_rating, other_rd)
        d_inverse += g * g * e * (1 - e)
        total += g * (score - e)

    d_squared = 1.0 / (_Q * _Q * d_inverse)
    precision = 1.0 / (rd * rd) + 1.0 / d_squared
    new_rating = rating + _Q / precision * total

    return new_rating, math.sqrt(1.0 / precision)


# Bots that changed names: ratings under the old name carry over.
RENAMED = {"revenge": "revenant"}


@dataclass
class Rating:
    rating: float = START_RATING
    rd: float = START_RD
    games: int = 0
    last_played: float = 0.0        # seconds since the epoch


class RatingBook:
    def __init__(self, path=None, rd_floor=RD_FLOOR, rd_growth_per_day=0.0,
                 clock=time.time):
        self.path = path
        self.rd_floor = rd_floor
        self.rd_growth_per_day = rd_growth_per_day
        self.clock = clock
        self.entries = {}

    # ---------------------------------------------------------------
    # files
    # ---------------------------------------------------------------

    @classmethod
    def load(cls, path, **kwargs):
        book = cls(path, **kwargs)

        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            for name, row in data.items():
                book.entries[RENAMED.get(name, name)] = Rating(**row)

        return book

    def save(self, path=None):
        path = path or self.path

        if not path:
            raise ValueError("no file to save the ratings to")

        data = {
            name: {
                "rating": round(r.rating, 3), "rd": round(r.rd, 3),
                "games": r.games, "last_played": r.last_played,
            }
            for name, r in self.entries.items()
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, sort_keys=True)

    # ---------------------------------------------------------------
    # ratings
    # ---------------------------------------------------------------

    def get(self, name):
        if name not in self.entries:
            self.entries[name] = Rating()

        return self.entries[name]

    def _rd_now(self, entry):
        """RD with the growth for the days since it last played."""
        if not self.rd_growth_per_day or not entry.last_played:
            return entry.rd

        days = max(0.0, (self.clock() - entry.last_played) / 86400)
        grown = math.sqrt(entry.rd ** 2 + (self.rd_growth_per_day * days) ** 2)

        return min(grown, RD_MAX)

    def record_game(self, places):
        """
        places: {name: place} for the players of one game (1 = best, ties
        share the average, e.g. two players tied for second are both 2.5).
        Returns {name: (old rating, new rating)}.
        """
        names = list(places)

        before = {
            n: (self.get(n).rating, self._rd_now(self.get(n))) for n in names
        }
        now = self.clock()
        change = {}

        for name in names:
            rating, rd = before[name]
            results = []

            for other in names:
                if other == name:
                    continue

                if places[name] < places[other]:
                    score = 1.0
                elif places[name] == places[other]:
                    score = 0.5
                else:
                    score = 0.0

                results.append((before[other][0], before[other][1], score))

            new_rating, new_rd = glicko_update(rating, rd, results)
            entry = self.entries[name]
            entry.rating = new_rating
            entry.rd = max(new_rd, self.rd_floor)
            entry.games += 1
            entry.last_played = now
            change[name] = (rating, new_rating)

        return change

    def leaderboard(self):
        """[(name, rating, rd, games)] best first."""
        rows = [(n, e.rating, e.rd, e.games) for n, e in self.entries.items()]

        return sorted(rows, key=lambda row: -row[1])

    def format_leaderboard(self):
        lines = [f"{'#':>3}  {'player':<28}{'rating':>8}{'RD':>7}{'games':>7}"]

        for rank, (name, rating, rd, games) in enumerate(
            self.leaderboard(), 1
        ):
            lines.append(f"{rank:>3}  {name:<28}{rating:>8.0f}{rd:>7.0f}{games:>7}")

        return "\n".join(lines)
