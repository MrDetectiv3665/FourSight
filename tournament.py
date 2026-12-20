"""
Arena and bracket tournaments between bots, with games running at the same
time in several processes.

    from foursight.tournament import run_arena, run_bracket

    result = run_arena(["vulture", "snowball", "placement:auto", ...],
                       time_control, minutes=30, concurrency=4)

Bots are named by their spec (see foursight.botspecs, e.g. "vulture",
"placement:2:prune"); the same spec twice becomes "vulture", "vulture#2".

Arena: every bot is in a queue. Whenever a game slot is free and four bots
are waiting, the four who have waited longest play (seats shuffled). A game
gives arena points by placement - 5 for first, 3 for second, 1 for third,
0 for last, ties sharing the points of the places they cover - and the four
go to the back of the queue. When the time is up either games still running
are aborted (they score nothing) or everything that started is played out.

Bracket (8, 16 or 32 bots, drawn at random):
    8:   two games, top 2 of each go through -> final
    16:  four games, winners go through      -> final
    32:  eight games, top 2 -> four games, winners -> final
A tie for a place is broken by points, then by chance.

Games run in worker processes, so bot specs must not use ":par" (the
processes are already the parallelism).
"""

import random
import time
from itertools import combinations, permutations
from concurrent.futures import (
    FIRST_COMPLETED, Future, ProcessPoolExecutor, wait,
)
from dataclasses import dataclass, field

from foursight.arena import Decision, display_name, play_game
from foursight.botspecs import make_factory
from foursight.clock import TimeControl
from foursight.pieces import Color
from foursight.scoring import ScoringRules

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)
ARENA_POINTS = (5, 3, 1, 0)


class GameAborted(Exception):
    pass


# -------------------------------------------------------------------
# points and names
# -------------------------------------------------------------------

def arena_points(places):
    """
    {name: place} -> {name: arena points}. Players sharing a place share
    the average of the points of the places they cover (two tied for
    second get (3 + 1) / 2 each).
    """
    ordered = sorted(places.values())
    points = {}

    for name, place in places.items():
        covered = [
            ARENA_POINTS[i] for i, other in enumerate(ordered)
            if other == place
        ]
        points[name] = sum(covered) / len(covered)

    return points


def unique_names(specs):
    """['a', 'a', 'b'] -> ['a', 'a#2', 'b']."""
    seen, names = {}, []

    for spec in specs:
        seen[spec] = seen.get(spec, 0) + 1
        names.append(spec if seen[spec] == 1 else f"{spec}#{seen[spec]}")

    return names


def spec_of(name):
    return name.split("#")[0]


# -------------------------------------------------------------------
# one game (runs in a worker process)
# -------------------------------------------------------------------

class _Abortable:
    """Wraps a player so the game stops once the arena's time is up."""

    def __init__(self, inner, deadline, clock):
        self.inner, self.deadline, self.clock = inner, deadline, clock
        self.name = getattr(inner, "name", "bot")

    def choose(self, match, info):
        if self.deadline is not None and self.clock() > self.deadline:
            raise GameAborted

        return self.inner.choose(match, info)


def play_job(job):
    """
    Play one game and return a plain dict (so it can cross processes):
    {"names": {seat name: bot name}, "places": {bot name: place},
     "points": {bot name: game points}, "reason", "plies", "pgn", "aborted"}.

    job: {"seating": {color name: bot name}, "time": "1+7", "seed": int,
          "max_plies": int, "deadline": epoch seconds or None,
          "walking_king_random": bool, "game_id": str or None}
    """
    seating = {Color[c]: name for c, name in job["seating"].items()}
    deadline = job.get("deadline")
    clock = job.get("clock", time.time)
    players = {
        color: _Abortable(
            make_factory(spec_of(name))(job["seed"] * 10 + i),
            deadline, clock,
        )
        for i, (color, name) in enumerate(seating.items())
    }
    control = TimeControl.parse(job["time"].replace("+", "|")) \
        if job["time"] else None

    try:
        outcome = play_game(
            players, control, ScoringRules(), job["max_plies"],
            walking_king_random=job.get("walking_king_random", True),
            # Bots are charged for the CPU time they use, not the wall
            # clock: with several games per core (or other programs
            # running) a bot that is merely starved would flag.
            clock=job.get("game_clock", time.process_time),
        )
    except GameAborted:
        return {"aborted": True, "seating": dict(job["seating"])}

    result = outcome.result

    return {
        "aborted": False,
        "seating": dict(job["seating"]),
        "places": {seating[c]: result.placements[c] for c in seating},
        "points": {seating[c]: result.points[c] for c in seating},
        "reason": result.reason,
        "plies": result.plies,
        "depths": {seating[c]: dict(getattr(players[c].inner, "depth_hist", {}))
                   for c in seating
                   if getattr(players[c].inner, "depth_hist", None)},
        "pgn": _safe_pgn(outcome, players, seating, job),
    }


def _safe_pgn(outcome, players, seating, job):
    """The game record; a failure writing it must not lose the game."""
    try:
        return outcome.pgn(
            names={c: display_name(players[c].inner) if hasattr(
                players[c].inner, "label") else seating[c] for c in seating},
            game_id=job.get("game_id"),
        )
    except Exception as error:               # pragma: no cover
        return f"; record could not be written: {error!r}\n"


# -------------------------------------------------------------------
# running jobs: processes, or inline for tests
# -------------------------------------------------------------------

class InlineExecutor:
    """Runs each job at once in this process (tests, concurrency=0)."""

    def submit(self, fn, *args):
        future = Future()

        try:
            future.set_result(fn(*args))
        except BaseException as error:           # noqa: BLE001
            future.set_exception(error)

        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def make_executor(concurrency):
    if not concurrency:
        return InlineExecutor()

    import multiprocessing

    from foursight.warmup import worker_init_from_env

    return ProcessPoolExecutor(
        max_workers=concurrency, mp_context=multiprocessing.get_context("spawn"),
        initializer=worker_init_from_env,      # warms up only if asked
    )


def record_ratings(book, result):
    """Update the rating book from a finished game (ratings are per spec;
    a game with the same spec twice is left out)."""
    by_spec = {spec_of(n): p for n, p in result["places"].items()}

    if len(by_spec) == len(result["places"]):
        book.record_game(by_spec)


# -------------------------------------------------------------------
# arena
# -------------------------------------------------------------------

@dataclass
class ArenaStanding:
    name: str
    points: float = 0.0
    games: int = 0
    firsts: int = 0
    place_sum: float = 0.0

    @property
    def avg_place(self):
        return self.place_sum / self.games if self.games else None


@dataclass
class ArenaResult:
    standings: list
    games: list = field(default_factory=list)       # job results, in order
    aborted: int = 0

    def depth_report(self):
        """Per bot, how deep its timed searches got (share of moves)."""
        total = {}

        for game in self.games:
            for name, hist in game.get("depths", {}).items():
                into = total.setdefault(name, {})

                for d, k in hist.items():
                    into[d] = into.get(d, 0) + k

        lines = []

        for name, hist in sorted(total.items()):
            n = sum(hist.values())
            shares = "  ".join(f"d{d}: {100 * k / n:.0f}%"
                               for d, k in sorted(hist.items()))
            lines.append(f"{name:<28}{shares}  ({n} searches)")

        return "\n".join(lines)

    def format(self):
        lines = [f"{'#':>3}  {'bot':<28}{'pts':>7}{'games':>7}{'1sts':>6}"
                 f"{'avg place':>11}"]

        for rank, s in enumerate(self.standings, 1):
            avg = f"{s.avg_place:.2f}" if s.games else "-"
            lines.append(f"{rank:>3}  {s.name:<28}{s.points:>7.1f}"
                         f"{s.games:>7}{s.firsts:>6}{avg:>11}")

        return "\n".join(lines)


class ArenaQueue:
    """
    Who plays next. Fair: the bots with the fewest games start first (ties
    broken at random, so a group that just finished is not simply put back
    together when the number of bots is a multiple of four). Among the
    equally eligible, the four that have shared the fewest games so far are
    chosen, and the seats are given so that each bot's colors stay even.
    """

    TRIES = 60

    def __init__(self, names, rng, anchors=(), reuse=False):
        # reuse: a bot stays in the queue while it plays, so it can be in
        # several games at once (four bots, four games at a time)
        self.reuse = reuse
        self.waiting = list(names)
        self.rng = rng
        self.played = {n: 0 for n in self.waiting}
        self.together = {}                     # frozenset pair -> games
        self.colors = {n: {c.name: 0 for c in SEATS} for n in self.waiting}
        # Bots every game must include at least one of (the bots under
        # test: a game between four other bots tells us nothing about them).
        self.anchors = set(anchors)

    def can_start(self):
        if len(self.waiting) < 4:
            return False

        return not self.anchors or any(n in self.anchors for n in self.waiting)

    def next_four(self):
        fixed = []

        if self.anchors:
            have = [n for n in self.waiting if n in self.anchors]
            fixed = [min(have, key=lambda n: (self.played[n],
                                              self.rng.random()))]

        four = self._pick(fixed)

        for name in four:
            if not self.reuse:
                self.waiting.remove(name)

            self.played[name] += 1

        for pair in combinations(four, 2):
            key = frozenset(pair)
            self.together[key] = self.together.get(key, 0) + 1

        seating = self._seat(four)

        for color, name in seating.items():
            self.colors[name][color] += 1

        return seating

    def _pick(self, fixed):
        """Four waiting bots including `fixed`: the fewest games first, the
        group that has shared the fewest games among equals."""
        rest = [n for n in self.waiting if n not in fixed]
        pool = sorted(rest, key=lambda n: (self.played[n], self.rng.random()))
        count = 4 - len(fixed)
        cutoff = self.played[pool[count - 1]]
        must = [n for n in pool if self.played[n] < cutoff]
        tied = [n for n in pool if self.played[n] == cutoff]
        need = count - len(must)
        best = None

        for _ in range(self.TRIES):
            pick = fixed + must + self.rng.sample(tied, need)
            score = sum(
                self.together.get(frozenset(pair), 0)
                for pair in combinations(pick, 2)
            )

            if best is None or score < best[0]:
                best = (score, pick)

        return best[1]

    def _seat(self, four):
        """The seating that gives each bot the color it has had least."""
        names = [c.name for c in SEATS]
        orders = list(permutations(four))
        self.rng.shuffle(orders)
        order = min(
            orders,
            key=lambda o: sum(self.colors[n][c] for n, c in zip(o, names)),
        )

        return dict(zip(names, order))

    def finished(self, names):
        """Back into the queue."""
        if self.reuse:
            return

        names = list(names)
        self.rng.shuffle(names)
        self.waiting.extend(names)


def run_arena(
    specs, time_control="1+7", minutes=10.0, concurrency=2, abort=False,
    max_plies=400, seed=0, book=None, on_game=None, executor=None,
    clock=time.time, poll=0.2, walking_king_random=True,
    anchor_prefix=None, reuse=False,
):
    """
    Run an arena for `minutes`. concurrency = games at the same time (0 runs
    them one by one in this process). abort=True stops games still running
    when the time is up (they score nothing); False plays them out.

    book: a ratings.RatingBook to update after every game. on_game(n, result)
    is called for every finished game (n = 1, 2, ...), e.g. to save its PGN.
    anchor_prefix: every game includes at least one bot whose name starts
    with it (e.g. "placement").
    reuse: the same bots may play in several games at once (see ArenaQueue).
    Returns an ArenaResult.
    """
    names = unique_names(specs)

    if len(names) < 4:
        raise ValueError("an arena needs at least four bots")

    rng = random.Random(seed)
    anchors = ([n for n in names if n.startswith(anchor_prefix)]
               if anchor_prefix else [])
    queue = ArenaQueue(names, rng, anchors, reuse)
    standings = {n: ArenaStanding(n) for n in names}
    games, aborted = [], 0
    slots = max(1, concurrency)
    executor = executor or make_executor(concurrency)
    started = clock()
    end = started + minutes * 60
    running = {}
    launched = 0

    try:
        while True:
            now = clock()

            while now < end and len(running) < slots and queue.can_start():
                launched += 1
                job = {
                    "seating": queue.next_four(), "time": time_control,
                    "seed": seed * 100000 + launched, "max_plies": max_plies,
                    "deadline": end if abort else None,
                    "walking_king_random": walking_king_random,
                    "game_id": f"arena.{launched}",
                }
                running[executor.submit(play_job, job)] = job

            if not running:
                break

            done, _ = wait(list(running), timeout=poll,
                           return_when=FIRST_COMPLETED)

            for future in done:
                job = running.pop(future)
                result = future.result()

                if result["aborted"]:
                    aborted += 1
                    continue

                games.append(result)
                points = arena_points(result["places"])

                for name, place in result["places"].items():
                    row = standings[name]
                    row.points += points[name]
                    row.games += 1
                    row.firsts += 1 if place == 1 else 0
                    row.place_sum += place

                if book is not None:
                    record_ratings(book, result)

                queue.finished(result["places"])

                if on_game is not None:
                    on_game(len(games), result)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    order = sorted(
        standings.values(),
        key=lambda s: (-s.points, s.avg_place if s.games else 99),
    )

    return ArenaResult(order, games, aborted)


# -------------------------------------------------------------------
# bracket
# -------------------------------------------------------------------

BRACKETS = {
    8: [2],            # advance this many from each game, then the final
    16: [1],
    32: [2, 1],
}


def bracket_entrants(specs, size, rng):
    """Exactly `size` names: a random sample, or the specs repeated."""
    if size not in BRACKETS:
        raise ValueError("a bracket has 8, 16 or 32 bots")

    pool = list(specs)

    if not pool:
        raise ValueError("no bots to play")

    if len(pool) >= size:
        chosen = rng.sample(pool, size)
    else:
        chosen = [pool[i % len(pool)] for i in range(size)]
        rng.shuffle(chosen)

    return unique_names(chosen)


def advancing(result, count, rng):
    """The `count` best of a game: by place, then points, then chance."""
    names = list(result["places"])
    rng.shuffle(names)
    names.sort(key=lambda n: (result["places"][n], -result["points"][n]))

    return names[:count]


def run_bracket(
    specs, size=8, time_control="1+7", concurrency=2, max_plies=400, seed=0,
    book=None, on_game=None, executor=None, walking_king_random=True,
):
    """
    Returns {"champion": name, "rounds": [[game results per round]]}.
    Games of a round are played at the same time.
    """
    rng = random.Random(seed)
    players = bracket_entrants(specs, size, rng)
    executor = executor or make_executor(concurrency)
    plan = BRACKETS[size] + [1]               # the last number is the final
    rounds, counter = [], 0

    try:
        for round_index, keep in enumerate(plan):
            final = round_index == len(plan) - 1
            groups = [players[i:i + 4] for i in range(0, len(players), 4)]
            jobs = []

            for group in groups:
                counter += 1
                shuffled = list(group)
                rng.shuffle(shuffled)
                jobs.append({
                    "seating": dict(zip((c.name for c in SEATS), shuffled)),
                    "time": time_control, "seed": seed * 100000 + counter,
                    "max_plies": max_plies, "deadline": None,
                    "walking_king_random": walking_king_random,
                    "game_id": f"bracket.{counter}",
                })

            futures = [executor.submit(play_job, job) for job in jobs]
            results = [f.result() for f in futures]
            rounds.append(results)

            for result in results:
                if book is not None:
                    record_ratings(book, result)

                if on_game is not None:
                    on_game(counter, result)

            players = [
                name for result in results
                for name in advancing(result, keep, rng)
            ]

            if final:
                break
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    return {"champion": players[0], "rounds": rounds}
