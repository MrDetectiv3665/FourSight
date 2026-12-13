"""
Tune the weights of the personality bots (foursight/personalities.py) while
keeping what makes each of them itself.

    py tools/tune_styles.py --bots hunter,balance,cycle --games 24
    py tools/tune_styles.py --all --resume --games 48     (overnight)

For each bot: games against random opponents from a benchmark set (the same
seatings for every candidate, so the comparison is fair), then a sweep over
its weights, each multiplied by 0.6 and by 1.5; a change that beats the best
so far by MARGIN places is kept. To stay true to the personality:

  * the two weights with the largest size (its identity) are never changed,
  * every factor stays between 0.4 and 2.5 and no weight changes sign.

The result is checked on games that were not used for the search, and is
written to foursight/style_tuning.json only when it is better there too
(--no-save to just look). Delete the file, or a bot's entry in it, to go
back to the original values.

The four hand-written styles (vulture, hunter, revenant, meddler) keep their
numbers in code, not in a profile; they are not tuned here.
"""

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import play_game  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.personalities import (  # noqa: E402
    TUNING_FILE, ProfileBot, load_tuning,
)
from foursight.scoring import ScoringRules  # noqa: E402

BENCHMARK = ["minimax", "vulture", "oppo", "mat", "koth", "phase", "cham",
             "planner", "thrifty", "bloomer", "sneak", "predator"]
SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)
FACTORS = (0.6, 1.5)
LIMITS = (0.4, 2.5)
MARGIN = 0.04        # places, to keep a change


def play_one(job):
    """One game; returns the tuned bot's place (ties averaged)."""
    name, factors, seat, others, seed, max_plies = job
    seating = list(others)
    seating.insert(seat, name)
    players = {}

    for i, (color, bot) in enumerate(zip(SEATS, seating)):
        player = make_factory(bot)(seed * 10 + i)

        if i == seat and factors is not None:
            player.tuning = factors

        players[color] = player

    outcome = play_game(players, None, ScoringRules(), max_plies)

    return outcome.result.placements[SEATS[seat]]


def seatings(name, games, seed):
    rng = random.Random(seed)
    pool = [b for b in BENCHMARK if b != name]

    return [(i % 4, tuple(rng.sample(pool, 3)), seed * 1000 + i)
            for i in range(games)]


def evaluate(pool, name, factors, plan, max_plies):
    jobs = [(name, factors, seat, others, seed, max_plies)
            for seat, others, seed in plan]
    places = pool.map(play_one, jobs)

    return sum(places) / len(places)


def weights_of(name, pool, max_plies):
    """The weight names the bot uses, and its identity (largest) ones."""
    bot = make_factory(name)(1)
    others = ("minimax", "vulture", "oppo")
    players = {c: make_factory(b)(i) for i, (c, b) in
               enumerate(zip(SEATS, (name, *others)))}
    players[SEATS[0]] = bot
    play_game(players, None, ScoringRules(), max_plies)

    return sorted(bot.seen_weights)


def tune_bot(pool, name, args):
    started = time.time()
    plan = seatings(name, args.games, 1)
    fresh = seatings(name, args.games * 2, 2)
    base = evaluate(pool, name, {}, plan, args.max_plies)
    one_round = time.time() - started       # real seconds per evaluation
    # The check on fresh games costs about four evaluations; the search
    # gets what is left of the cap.
    stop_at = (
        started + args.max_seconds - 4 * one_round if args.max_seconds
        else None
    )
    out_of_time = False
    keys = weights_of(name, pool, args.max_plies)
    factors = {}
    best = base
    print(f"\n{name}: start {base:.2f} (average place, lower is better), "
          f"{len(keys)} weights", flush=True)

    for sweep in range(args.sweeps):
        changed = False

        for key in keys:
            if out_of_time:
                break

            if key in IDENTITY.get(name, ()):
                continue

            current = factors.get(key, 1.0)

            for step in FACTORS:
                candidate = current * step

                if not LIMITS[0] <= candidate <= LIMITS[1]:
                    continue

                if stop_at is not None and time.time() + one_round > stop_at:
                    out_of_time = True
                    break

                trial = dict(factors)
                trial[key] = candidate
                score = evaluate(pool, name, trial, plan, args.max_plies)

                if score < best - MARGIN:
                    best, factors, changed = score, trial, True
                    current = candidate
                    print(f"  {key} x{candidate:.2f}: {score:.2f}", flush=True)

            if out_of_time:
                break

        if not changed or out_of_time:
            break

    if out_of_time:
        print(f"  time cap ({args.max_seconds:.0f}s) reached, "
              f"stopping the search", flush=True)

    kept = {k: round(v, 3) for k, v in factors.items() if abs(v - 1) > 1e-9}
    before = after = float("nan")

    if kept:                                # nothing to check otherwise
        before = evaluate(pool, name, {}, fresh, args.max_plies)
        after = evaluate(pool, name, kept, fresh, args.max_plies)

    better = bool(kept) and after < before - KEEP_MARGIN
    if not kept:
        print(f"{name}: no change beat the start ({base:.2f}), so nothing "
              f"to check; left as it was ({time.time() - started:.0f}s)",
              flush=True)
    else:
        print(f"{name}: search {base:.2f} -> {best:.2f}; fresh games "
              f"{before:.2f} -> {after:.2f}: "
              f"{'KEEP' if better else 'not better, left as it was'} "
              f"({time.time() - started:.0f}s)", flush=True)

    return kept if better else None


def parse_try(text):
    """"pacif:capture=0.65;manip:provoke=1.25,capture=1.5" ->
    [("pacif", {"capture": 0.65}), ("manip", {...})]"""
    out = []

    for part in text.split(";"):
        part = part.strip()

        if not part:
            continue

        name, _, rest = part.partition(":")
        factors = {}

        for item in rest.split(","):
            key, eq, value = item.partition("=")

            if not eq:
                raise SystemExit(f"--try: expected key=factor in {item!r}")

            factors[key.strip()] = float(value)

        out.append((name.strip(), factors))

    return out


def try_bot(pool, name, factors, saved, args):
    """Play exactly these multipliers (on top of what is saved) against
    the current settings, on the same fresh games. No search, so no
    selection bias: KEEP only if clearly better."""
    started = time.time()
    plan = seatings(name, args.games, 2)
    keys = set(weights_of(name, pool, args.max_plies))
    unused = [k for k in factors if k not in keys]

    if unused:
        print(f"{name}: never asks for {', '.join(unused)} in a game, so "
              f"those multipliers do nothing", flush=True)

    candidate = dict(saved)

    for key, value in factors.items():
        candidate[key] = round(candidate.get(key, 1.0) * value, 3)

    before = evaluate(pool, name, dict(saved), plan, args.max_plies)
    after = evaluate(pool, name, candidate, plan, args.max_plies)
    better = after < before - KEEP_MARGIN
    print(f"{name}: {factors} -> {before:.2f} -> {after:.2f}: "
          f"{'KEEP' if better else 'not better, left as it was'} "
          f"({time.time() - started:.0f}s)", flush=True)

    return candidate if better else None


IDENTITY = {}
LOG_FILE = os.path.join(os.path.dirname(TUNING_FILE), "style_tuning_log.json")


def load_log():
    try:
        with open(LOG_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


SHARED = ("mate", "mate_any")      # every bot takes a mate: never changed
KEEP_MARGIN = 0.08   # places, better on the fresh games too


def identity_weights(name):
    """The two largest weights (by size) the bot ever asks for."""
    from foursight.personalities import REGISTRY

    bot = REGISTRY[name](1)
    sizes = {}

    # the profile at the start position of a game
    from foursight.match import Match
    from foursight.personalities import Context

    try:
        match = Match()
        ctx = Context(match)
        bot.assign(ctx)
        profile = bot.profile(ctx)
        sizes = {k: abs(v) for k, v in profile.w.items()}

        for role_weights in profile.roles.values():
            for k, v in role_weights.items():
                sizes[k] = max(sizes.get(k, 0), abs(v))
    except Exception:                      # pragma: no cover
        sizes = {}

    for shared in SHARED:
        sizes.pop(shared, None)

    return tuple(SHARED) + tuple(
        k for k, _ in sorted(sizes.items(), key=lambda kv: -kv[1])[:2]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bots", help="comma separated names")
    ap.add_argument("--all", action="store_true",
                    help="every profile bot (it takes hours: see --resume)")
    ap.add_argument("--resume", action="store_true",
                    help="skip bots already tried (listed in style_tuning_log.json)")
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="most real (wall-clock) seconds per bot, search and\n"
                         "check together (0 = no limit)")
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--try", dest="try_", metavar="SPEC",
                    help='play exact multipliers instead of a sweep, e.g.\n'
                         '"pacif:capture=0.65;manip:provoke=1.25,capture=1.5"\n'
                         "(on top of what is saved, same fresh games for\n"
                         "both; use --games 48 or more)")
    args = ap.parse_args()

    if args.try_:
        results = load_tuning()

        with Pool(args.processes) as pool:
            for name, factors in parse_try(args.try_):
                if not isinstance(make_factory(name)(1), ProfileBot):
                    print(f"{name}: not a profile bot, skipped")
                    continue

                kept = try_bot(pool, name, factors,
                               dict(results.get(name, {})), args)

                if kept and not args.no_save:
                    results[name] = kept

                    with open(TUNING_FILE, "w", encoding="utf-8") as f:
                        json.dump(results, f, indent=2, sort_keys=True)

                    print(f"  saved to {TUNING_FILE}", flush=True)

        return

    if args.all:
        from foursight.personalities import REGISTRY

        names = [n for n, make in REGISTRY.items()
                 if isinstance(make(1), ProfileBot)]
    elif args.bots:
        names = [b.strip() for b in args.bots.split(",") if b.strip()]
    else:
        ap.error("give --bots or --all")

    results = load_tuning()
    tried = load_log()

    if args.resume:
        names = [n for n in names if n not in tried]

    for name in names:
        bot = make_factory(name)(1)

        if not isinstance(bot, ProfileBot):
            print(f"{name}: not a profile bot, skipped")
            continue

        IDENTITY[name] = identity_weights(name)

    with Pool(args.processes) as pool:
        for name in names:
            if name not in IDENTITY:
                continue

            print(f"{name}: identity weights (not changed): "
                  f"{', '.join(IDENTITY[name]) or 'none found'}")
            kept = tune_bot(pool, name, args)
            tried[name] = "changed" if kept else "unchanged"

            if not args.no_save:
                with open(LOG_FILE, "w", encoding="utf-8") as f:
                    json.dump(tried, f, indent=2, sort_keys=True)

            if kept:
                results[name] = kept

                if not args.no_save:
                    with open(TUNING_FILE, "w", encoding="utf-8") as f:
                        json.dump(results, f, indent=2, sort_keys=True)

                    print(f"  saved to {TUNING_FILE}")


if __name__ == "__main__":
    main()
