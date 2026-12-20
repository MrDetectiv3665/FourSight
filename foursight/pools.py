"""Which rating pool a game's Elo tags belong to, and what counts as a strong
player in it.

chess.com keeps a separate FFA rating per time control (the leaderboards are
Standard / Blitz / Bullet / Hyperbullet), and the Elo tags of a PGN4 are the
rating in the pool of THAT game: the same player is ~3200 in a 10 minute game,
~2800 in a 4 minute one and ~2400 in a 1 minute one (Clock_bht in our
corpus). A single `min Elo` therefore means different things; use
`min_elo_for` instead.

The pool of a time control is inferred from the rating levels in the corpus,
the archive labels and the leaderboards (2026-12-19), e.g. Luxeix: 10 min and
1|7 ~3400 (Rapid), 4 min ~3065 (Blitz board 3074), 3 min / 1 min / 1|1 ~2730
(Bullet board 2732); LucianoBonfico 1 min ~2246 (Bullet 2246), 4 min ~2590
(Blitz 2599); 15 / 30 s and 6 s games are Hyperbullet.
"""
import re

# (good player, strong player) per pool. "Standard" is the Rapid board (top 20
# cuts off at 3028.8; 2439 = rank 385 of 12430 active, 2262.7 = rank 938), so
# "good" 2300 is about the top 800 / 7% and "strong" 2440 about the top 400 /
# 3%. Blitz/Bullet/Hyper "strong" = the rating of #20 on the leaderboard
# (2387 / 2085 / 1478, 2026-12-19; a much smaller group, ~top 20 of the
# board), and their "good" values are a guess (a few hundred below that).
FLOORS = {
    "standard": (2300, 2440),
    "blitz": (2000, 2387),
    "bullet": (1800, 2085),
    "hyperbullet": (1300, 1478),
}


def seconds(tc, old_format=False):
    """(base, increment) in seconds of a TimeControl tag. Files collected
    early (their [Date] reads like 'Tue Jul 07 2026 ... GMT', see
    `is_old_format`) wrote minutes ('10+0', '1+7'); newer ones seconds
    ('600+0', '60+7', '15+0'). A trailing D (delay) is ignored. None when it
    cannot be read."""
    m = re.match(r"^\s*(\d+)\s*\+\s*(\d+)", tc or "")

    if not m:
        return None

    base, inc = int(m.group(1)), int(m.group(2))

    return (base * 60 if old_format else base), inc


def is_old_format(tags):
    """True for the first collection's files, whose TimeControl is in minutes."""
    return "GMT" in str(tags.get("Date", ""))


def pool_of(tc, old_format=False):
    t = seconds(tc, old_format)

    if t is None:
        return "standard"

    base, inc = t

    if base >= 480:
        return "standard"

    if base >= 240:
        return "blitz"

    if base >= 60:
        return "standard" if inc >= 5 else "bullet"

    return "hyperbullet"


def min_elo_for(tags, strong=False):
    """The rating a player needs in this game's pool to count as a good
    (strong=False) or a top (strong=True) player."""
    return FLOORS[pool_of(tags.get("TimeControl"), is_old_format(tags))][1 if strong else 0]


def file_pool(path):
    """The rating pool of a game file (from its tags)."""
    head = open(path, errors="ignore").read(4000)
    tc = re.search(r'\[TimeControl "([^"]*)"', head)
    date = re.search(r'\[Date "([^"]*)"', head)

    return pool_of(tc.group(1) if tc else None, bool(date and "GMT" in date.group(1)))


def wanted(path, choice):
    """choice: all | standard | fast (blitz, bullet, hyperbullet) or a pool name."""
    if choice in (None, "", "all"):
        return True

    p = file_pool(path)

    return p != "standard" if choice == "fast" else p == choice