"""One tested seat against three baseline seats, from book start positions.

    TETRARCH_DIR=... py tools/lone_ab.py "placement:auto:nobook:mt1" \
        "placement:auto:nobook:mt1:savecap" --positions 30 --max-plies 120

Why: in a 2 v 2 head to head (tools/endgame_ab.py) the two seats of one spec
are neighbours of the other spec's seats and can gang up on them, which can
make a spec look better or worse than it plays. Here the spec under test
never has a partner: it holds ONE seat, the other three are the baseline
field (spec A unless --field says otherwise).

Per start position (a position of Tetrarch's FFA book, books/book-ffa20k.txt:
8 random plies from some setup, balanced and with all four seats alive):
  - one reference game, all four seats spec A (gives A's place at every seat);
  - four test games, spec B on one seat and the field on the others.
The measure is B's final place in its seat minus A's place in the same seat
of the reference game (negative = B better), averaged over the four seats,
then over positions, with a standard error over positions. Places are the
ranking by points over all four colours (ties share), as in endgame_ab.

The baseline spec should be nobook (the opening book steers a position that
is not an opening). Games stop at --max-plies, where the places stand.
"""

import argparse
import math
import multiprocessing
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import play_game  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.clock import TimeControl  # noqa: E402
from foursight.fen4 import book_positions, match_from_fen4  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.scoring import ScoringRules  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the modern-setup positions of Tetrarch's FFA book ship with the project, so
# nothing else is needed; --book points at another file
DEFAULT_BOOK = os.path.join(HERE, "books", "book-ffa20k-modern.txt")


def play_one(job):
    field, tested, lone, index, fen, time_text, max_plies, seed = job
    match0 = match_from_fen4(fen)
    game = match0.game
    start = dict(match0.points)
    players = {}

    for i, color in enumerate(Color):
        spec = tested if lone == i else field
        players[color] = make_factory(spec)(seed * 10 + i)

    control = (None if time_text == "none"
               else TimeControl.parse(time_text.replace("+", "|")))
    outcome = play_game(players, control, ScoringRules(), max_plies,
                        game=game, ply=0, points=start,
                        clock=time.process_time if control else time.perf_counter)
    pts = outcome.result.points
    place = {i: 1 + sum(pts[d] > pts[c] for d in Color)
             + sum(pts[d] == pts[c] for d in Color if d is not c) / 2
             for i, c in enumerate(Color)}

    for player in players.values():
        close = getattr(player, "close", None)

        if close:
            close()

    return index, lone, place, outcome.result.plies


def mean_se(xs):
    k = len(xs)
    m = sum(xs) / k
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (k - 1)) if k > 1 else 0.0
    return m, sd / math.sqrt(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", help="baseline spec (the reference game and the field)")
    ap.add_argument("b", help="spec under test (one seat at a time)")
    ap.add_argument("--field", default=None,
                    help="spec of the three other seats in the test games "
                         "(default: A)")
    ap.add_argument("--positions", type=int, default=20)
    ap.add_argument("--book", default=DEFAULT_BOOK)
    ap.add_argument("--setups", default=None,
                    help="comma list of book setups to draw from "
                         "(byg, classic, modern, rg, by); default all")
    ap.add_argument("--pool", default=None, metavar="A:B",
                    help="draw starts only from positions A..B of the book file "
                         "(after --setups): tools/evolve.py keeps 0:HOLDOUT "
                         "for the final confirmation")
    ap.add_argument("--time", default="none")
    ap.add_argument("--max-plies", type=int, default=120)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stall", type=int, default=1800)
    ap.add_argument("--allow-python", action="store_true",
                    help="run even if the native library lacks a feature a spec needs")
    args = ap.parse_args()
    from foursight import native as _native
    _native.require_current_library([args.a, args.b], args.allow_python)

    book = book_positions(args.book)

    if args.setups:
        want = set(args.setups.split(","))
        book = [(n, f) for n, f in book if n in want]

    if args.pool:
        lo, hi = (int(x) for x in args.pool.split(":"))
        book = book[lo:hi]

    rng = random.Random(args.seed)
    picks = rng.sample(range(len(book)), args.positions)
    field = args.field or args.a
    jobs = []

    for i in picks:
        fen = book[i][1]
        jobs.append((args.a, args.a, None, i, fen, args.time, args.max_plies, i))

        for seat in range(4):
            jobs.append((field, args.b, seat, i, fen, args.time,
                         args.max_plies, i))

    print(f"{len(picks)} book starts, {len(jobs)} games: A {args.a}  "
          f"B {args.b}  field {field}", flush=True)
    from foursight.version import describe

    print(f"build: {describe()}  seed {args.seed}  time {args.time}  "
          f"max-plies {args.max_plies}", flush=True)
    started = time.time()
    ref, lone = {}, {}

    with Pool(args.processes) as pool:
        results = pool.imap_unordered(play_one, jobs)
        done = 0

        while True:
            try:
                index, seat, place, plies = results.next(timeout=args.stall)
            except StopIteration:
                break
            except multiprocessing.TimeoutError:
                print("no game finished for a long time; using what is in",
                      flush=True)
                break

            done += 1

            if seat is None:
                ref[index] = place
            else:
                lone[(index, seat)] = place[seat]

            who = "ref" if seat is None else f"B@{list(Color)[seat].name[0]}"
            print(f"game {done}/{len(jobs)}: start {index} {who} {plies} plies"
                  f"  ({time.time() - started:.0f}s)", flush=True)

    per_start, per_seat = [], {s: [] for s in range(4)}

    for index in picks:
        if index not in ref:
            continue

        d = []

        for seat in range(4):
            if (index, seat) in lone:
                x = lone[(index, seat)] - ref[index][seat]
                d.append(x)
                per_seat[seat].append(x)

        if d:
            per_start.append(sum(d) / len(d))

    k = len(per_start)

    if k < 2:
        print("too few finished starts")
        return

    m, se = mean_se(per_start)
    print(f"\n{k} starts: B (lone) minus A final place {m:+.3f} +/- {se:.3f} "
          f"(z {m / se if se else 0:+.2f}; negative = B better); B better in "
          f"{sum(x < 0 for x in per_start)}, A better in "
          f"{sum(x > 0 for x in per_start)}, level in "
          f"{sum(x == 0 for x in per_start)}")

    for seat in range(4):
        if len(per_seat[seat]) > 1:
            sm, sse = mean_se(per_seat[seat])
            print(f"  seat {list(Color)[seat].name:6s} {sm:+.3f} +/- {sse:.3f} "
                  f"({len(per_seat[seat])} starts)")

    b_all = list(lone.values())
    a_all = [v for index in picks if index in ref for v in ref[index].values()]
    print(f"mean place of the lone B seat {sum(b_all) / len(b_all):.3f}; "
          f"A seats in the reference games {sum(a_all) / len(a_all):.3f}")


if __name__ == "__main__":
    main()
