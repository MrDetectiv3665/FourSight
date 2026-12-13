"""
Head to head between two engine specs, two of each in every game
(A B A B, then B A B A), so seat and opponent effects cancel.

    py tools/engine_ab.py "placement:auto:mt0.5" "placement:auto:mt0.5:sched8-5-4-3" --games 12
    py tools/engine_ab.py "placement:auto:mt0.5" "placement:auto:mt0.5:kc0.2:kp0.1" --games 12 --time none
    py tools/engine_ab.py A B --games 200 --time 30s --save games_ab   (keeps every game)

Prints each side's average place (lower is better), average points and
the share of games it finished ahead of the other side's best. With few
games this is noisy: a difference under about 0.15 places means nothing.
Use --time 1+1 style clocks to test time management; with "none" the
timed search thinks `mtX` seconds per move.
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import play_game  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.clock import TimeControl  # noqa: E402
from foursight.earlystop import comparison_decided  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.scoring import ScoringRules  # noqa: E402

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


def side_of_seats(game_no):
    """Which side (0 = A, 1 = B) sits in each of the four seats."""
    flip = game_no % 2
    return [(i + flip) % 2 for i in range(4)]


def play_one(job):
    spec_a, spec_b, game_no, time_text, max_plies, early, save_dir = job
    flip = game_no % 2             # A in seats 0,2 or in seats 1,3
    side = side_of_seats(game_no)  # 0 = A, 1 = B, by seat (not by spec text,
    specs = [spec_b if s else spec_a for s in side]   # so A == B also works)
    players = {
        color: make_factory(spec)(game_no * 10 + i)
        for i, (color, spec) in enumerate(zip(SEATS, specs))
    }
    control = (
        None if time_text == "none"
        else TimeControl.parse(time_text.replace("+", "|"))
    )
    side_a = [c for c, s in zip(SEATS, side) if s == 0]
    side_b = [c for c, s in zip(SEATS, side) if s == 1]
    stop = (None if early == "off" else
            lambda match: comparison_decided(match, side_a, side_b) is not None)
    outcome = play_game(players, control, ScoringRules(), max_plies,
                        clock=time.process_time if control else time.perf_counter,
                        stop=stop, stop_record=(early == "verify"))
    result = outcome.result

    if save_dir:
        # "A <spec>" / "B <spec>" as the names, so a seat shows its side
        names = {c: f"{'AB'[s]} {spec}"
                 for c, spec, s in zip(SEATS, specs, side)}
        folder, tag = save_dir
        os.makedirs(folder, exist_ok=True)

        with open(os.path.join(folder, f"ab_{tag}_{game_no + 1}.txt"), "w",
                  encoding="utf-8") as f:
            f.write(outcome.pgn(names=names,
                                game_id=f"ab.{tag}.{game_no + 1}"))

    for player in players.values():
        close = getattr(player, "close", None)

        if close:
            close()

    a = [result.placements[c] for c in side_a]
    b = [result.placements[c] for c in side_b]
    pa = [result.points[c] for c in side_a]
    pb = [result.points[c] for c in side_b]

    depths = {}

    for player, spec, s in zip(players.values(), specs, side):
        # the same spec on both sides is reported as "A ..." and "B ..."
        key = spec if spec_a != spec_b else f"{'AB'[s]} {spec}"
        hist = depths.setdefault(key, {})

        for d, n in getattr(player, "depth_hist", {}).items():
            hist[d] = hist.get(d, 0) + n

    # "verify": the game was played out; was the early call right?
    wrong = None

    if early == "verify" and outcome.early_ply is not None:
        wrong = sum(a) != 3 and sum(a) != 7

    return a, b, pa, pb, result.plies, depths, outcome.early_ply, wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--time", default="none")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--save", metavar="DIR", default=None,
                    help="write every game here as ab_<date>_<time>_<n>.txt "
                         "(the date/time of the run's start, so runs never "
                         "overwrite each other; with the per-move search "
                         "log); player names start with A or B")
    ap.add_argument("--warmup", type=float, default=None, metavar="SECONDS",
                    help="PyPy's JIT needs about a minute of searching to get "
                         "fast: each worker first searches recorded positions "
                         "for this long (default 0: measured to make no difference)")
    ap.add_argument("--no-early", action="store_true",
                    help="play every game to its end (no early stop)")
    ap.add_argument("--verify", action="store_true",
                    help="play to the end, and report whether the early "
                         "stop would have been right")
    args = ap.parse_args()

    early = "off" if args.no_early else "verify" if args.verify else "on"
    tag = time.strftime("%Y%m%d_%H%M%S")
    save = (args.save, tag) if args.save else None
    jobs = [(args.a, args.b, i, args.time, args.max_plies, early, save)
            for i in range(args.games)]
    stopped, wrong_calls = 0, 0
    started = time.time()
    places_a, places_b, points_a, points_b = [], [], [], []
    depth_hist = {}

    # A "par" player starts worker processes of its own, which a worker of
    # a Pool (daemonic) may not: play the games one after another here.
    serial = any(":par" in spec or spec.endswith("par")
                 for spec in (args.a, args.b))
    from foursight.warmup import default_seconds, warm_up_specs, worker_init

    warm = default_seconds() if args.warmup is None else args.warmup

    if serial:
        warm_up_specs([args.a, args.b], warm)
        pool = None
    else:
        pool = Pool(args.processes, initializer=worker_init,
                    initargs=(warm, [args.a, args.b]))
    results = map(play_one, jobs) if serial else pool.imap_unordered(
        play_one, jobs)

    try:
        for n, (a, b, pa, pb, plies, depths, early_ply, wrong) in enumerate(
            results, 1
        ):
            stopped += early_ply is not None
            wrong_calls += bool(wrong)
            places_a += a
            places_b += b
            points_a += pa
            points_b += pb

            for spec, hist in depths.items():
                total = depth_hist.setdefault(spec, {})

                for d, k in hist.items():
                    total[d] = total.get(d, 0) + k

            print(f"game {n}/{args.games}: A {sum(a) / 2:.1f}  "
                  f"B {sum(b) / 2:.1f}  ({plies} plies"
                  + (f", decided at ply {early_ply}" if early_ply is not None
                     else "")
                  + f", {time.time() - started:.0f}s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    def mean(xs):
        return sum(xs) / len(xs)

    print(f"\nA {args.a}\n   avg place {mean(places_a):.2f}   "
          f"avg points {mean(points_a):.1f}")
    print(f"B {args.b}\n   avg place {mean(places_b):.2f}   "
          f"avg points {mean(points_b):.1f}")

    if early != "off":
        print(f"early stop: {stopped}/{args.games} games decided early"
              + (f"; wrong calls {wrong_calls}" if early == "verify" else ""))

    for spec, hist in depth_hist.items():
        total = sum(hist.values())

        if total:
            shares = "  ".join(f"d{d}: {100 * k / total:.0f}%"
                               for d, k in sorted(hist.items()))
            print(f"depth reached, {spec}: {shares}  ({total} searches)")


if __name__ == "__main__":
    main()
