"""
Play full games between engines and save each game as a PGN.

Run from the project root (the folder that contains foursight/):

    py tools/play.py                                  # search vs 3 random players
    py tools/play.py --players search:2,greedy,random,random --time 1+7
    py tools/play.py --players search:2,random,random,random --games 4 --time none
    py tools/play.py --series search:1,greedy,random,random --games 2

Players are listed in the order Red, Blue, Yellow, Green:
    human         you: type moves at the prompt (see foursight/human.py)
    random        random legal moves
    greedy        takes the most valuable capture it can
    search:N      max^n search N plies deep (default 2), no time management
    placement:N   same search, but maximizing expected finishing place
    placement:auto   iterative deepening that uses the clock (with --time none
                  it thinks 1 second a move). Same for search:auto.
    placement:N:Q:B  N plies plus capture resolution of Q captures, looking at
                  the best B captures each time (default Q=3, B=3; Q=0 off; auto uses
                  Q=2 so it reaches more depth). placement leaves out obvious blunders by default (:noprune turns it
                  off; :prune turns it on for search)
                  and :par to spread the root moves over all CPU cores.
                  placement orders moves (mates, captures, checks...) and
                  searches only the best 8 per node by default (:beamN changes
                  N, :notiered turns both off; for search use :tiered, :beamN).
    vulture, hunter, revenant, meddler, and 61 more personalities, by short
                  name or by the long name from the notes (assassin = killer,
                  chameleon = cham ...). hunter:weakest hunts the weakest king.
                  `py tools/play.py --list` prints them all.

--time          1+7  1|7  10min  30sec ... or "none" for no clocks. Time spent
                thinking is real wall-clock time, so a slow search can flag.
--games N       number of games (same seats each time, different seeds)
--set           like --series, but plays every one of the 24 possible seatings
                of the four players (six groups of four rotations), --games
                per seating; files are set_N_game_M.pgn. A bot given
                hidden traits (gambler/vengeful+greedy, gambler/?) shows them
                in the PGN names, e.g. gambler[vengeful+greedy].
--series        (its games are saved as series_N_game_M.pgn in --pgn-dir; N is
                the next free series number, or --start-number)
                instead rotate the listed players through every seat; N games
                per seating, then print average placement per player
--still-kings   resigned players' kings do not walk (for analysis)
--pause         bots move when you press the space bar (for playtests)
--pgn-dir DIR   where the .pgn files go (default: games)
--start-number N   number of the first game (files are game_N.pgn). Default:
                the next number not used in the folder, so earlier games are
                never overwritten. Seeds follow the game number, so the same
                number replays the same game.
--ratings FILE  (series) Glicko ratings, start 1500 / RD 120, updated after each
                game; default ratings.json, --no-ratings to skip
--list          print every personality and exit
--max-plies N   stop a game after N plies (default 600)
--manual-walking-king   walking kings are moved by their player (analysis)
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import (  # noqa: E402
    GreedyPlayer, RandomPlayer, SearchPlayer, all_seatings, cyclic_seatings,
    play_game,
    run_series,
)
from foursight import botspecs  # noqa: E402
from foursight.clock import TimeControl  # noqa: E402
from foursight.human import Announced, HumanPlayer, Paused  # noqa: E402
from foursight.personalities import LONG_NAMES, REGISTRY  # noqa: E402
from foursight.styles import Hunter  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.ratings import RatingBook  # noqa: E402
from foursight.scoring import ScoringRules  # noqa: E402

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


def make_factory(spec):
    try:
        return botspecs.make_factory(spec)
    except ValueError as error:
        raise SystemExit(str(error))


def next_series_number(folder, prefix="series"):
    """One more than the highest <prefix>_N_game_M.pgn number in `folder`."""
    highest = 0

    if os.path.isdir(folder):
        for name in os.listdir(folder):
            stem, ext = os.path.splitext(name)
            parts = stem.split("_")

            if (
                ext == ".pgn" and len(parts) == 4 and parts[0] == prefix
                and parts[1].isdigit() and parts[2] == "game"
            ):
                highest = max(highest, int(parts[1]))

    return highest + 1


def next_game_number(folder):
    """One more than the highest game_N.pgn already in `folder` (1 if none)."""
    highest = 0

    if os.path.isdir(folder):
        for name in os.listdir(folder):
            stem, ext = os.path.splitext(name)

            if ext == ".pgn" and stem.startswith("game_") \
                    and stem[5:].isdigit():
                highest = max(highest, int(stem[5:]))

    return highest + 1


def print_roster():
    """Every personality: short name, and the long names that mean it."""
    longs = {}

    for long_name, short in LONG_NAMES.items():
        longs.setdefault(short, []).append(long_name)

    print("random, greedy, search:N, placement:N")
    print(f"{len(REGISTRY)} personalities (short name: long names):")

    for name in sorted(REGISTRY):
        print(f"  {name:<10}{', '.join(longs.get(name, []))}")


def parse_time(text):
    if text.strip().lower() in ("none", "off", "0"):
        return None

    return TimeControl.parse(text.replace("+", "|"))


def describe(outcome):
    r = outcome.result
    pts = "  ".join(
        f"{c.name[:1]}={r.points[c]}" for c in SEATS
    )
    places = "  ".join(f"{r.placements[c]:g}" for c in SEATS)

    return f"{r.reason}, {r.plies} plies | points {pts} | places {places}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--players", default="search:2,random,random,random")
    parser.add_argument("--series", default=None)
    parser.add_argument("--set", default=None,
                        help="like --series, but every one of the 24 seatings\n"
                             "(6 groups of 4 rotations), --games per seating")
    parser.add_argument("--time", default="1+7")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pgn-dir", default="games")
    parser.add_argument("--start-number", type=int, default=None)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--warmup", type=float, default=None, metavar="SECONDS",
                        help="before the first game, search recorded positions "
                             "this long (default 0: it did not speed up PyPy)")
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--resume", default=None, metavar="FILE",
                        help="continue from the position after the moves in "
                        "FILE (the chess-melee log, one round a line)")
    parser.add_argument("--still-kings", action="store_true",
                        help="resigned players' kings stay put instead of walking (analysis)")
    parser.add_argument("--ratings", default="ratings.json",
                        help="Glicko ratings file updated after every game of a\n"
                             "series (default ratings.json)")
    parser.add_argument("--no-ratings", action="store_true")
    parser.add_argument("--pause", action="store_true",
                        help="each bot moves when you press the space bar\n"
                             "(Enter outside Windows); not charged to its clock")
    parser.add_argument("--no-clear", action="store_true",
                        help="keep the board of every turn on screen (by default a\n"
                             "human game clears the screen each turn and shows\n"
                             "every move so far, then the board)")
    parser.add_argument("--manual-walking-king", action="store_true",
                        help="the player of a resigned/flagged color moves\n"
                             "its walking king instead of it moving at random")
    args = parser.parse_args()

    if args.no_clear:
        import foursight.human as _human
        _human.AUTO_CLEAR = False

    if args.list:
        print_roster()
        return

    time_control = parse_time(args.time)
    rules = ScoringRules(walking_kings_move=not args.still_kings)

    if args.series or args.set:
        kind = "set" if args.set else "series"
        specs = [s.strip() for s in (args.set or args.series).split(",")]

        if len(specs) != 4:
            raise SystemExit(f"--{kind} needs four players")

        entrants = {f"{i + 1}:{s}": make_factory(s)
                    for i, s in enumerate(specs)}
        os.makedirs(args.pgn_dir, exist_ok=True)
        series_number = (
            args.start_number if args.start_number is not None
            else next_series_number(args.pgn_dir, kind)
        )

        book = None if args.no_ratings else RatingBook.load(args.ratings)

        def save_game(counter, seating, outcome):
            if book is not None:
                places = {
                    name.split(":", 1)[1]: outcome.result.placements[color]
                    for color, name in seating.items()
                }

                if len(places) == 4:          # the same bot twice: no rating
                    book.record_game(places)
                    book.save()

            path = os.path.join(
                args.pgn_dir, f"{kind}_{series_number}_game_{counter}.pgn"
            )

            with open(path, "w", encoding="utf-8") as f:
                f.write(outcome.pgn(game_id=f"{series_number}.{counter}"))

            print(f"{kind} {series_number} game {counter}: "
                  f"{describe(outcome)} -> {path}", flush=True)

        summary = run_series(
            entrants,
            (all_seatings if kind == "set" else cyclic_seatings)(
                list(entrants)),
            time_control,
            games_per_seating=args.games, seed=args.seed,
            rules=rules, max_plies=args.max_plies, on_game=save_game,
        )

        print(f"{'player':<16}{'games':>6}{'avg place':>11}{'avg pts':>9}{'1sts':>6}")

        for name, s in summary.items():
            print(f"{name:<16}{s['games']:>6}{s['avg_placement']:>11.2f}"
                  f"{s['avg_points']:>9.1f}{s['firsts']:>6}")
        return

    specs = [s.strip() for s in args.players.split(",")]

    if len(specs) != 4:
        raise SystemExit("--players needs four entries (Red, Blue, Yellow, Green)")

    factories = [make_factory(s) for s in specs]
    os.makedirs(args.pgn_dir, exist_ok=True)

    from foursight.warmup import default_seconds, warm_up_specs

    warm_up_specs(specs, default_seconds() if args.warmup is None
                  else args.warmup)

    first = (
        args.start_number if args.start_number is not None
        else next_game_number(args.pgn_dir)
    )

    for offset in range(args.games):
        game_number = first + offset
        seed = args.seed * 1000 + game_number
        players = {
            color: factories[i](seed * 10 + i)
            for i, color in enumerate(SEATS)
        }

        if any(isinstance(p, HumanPlayer) for p in players.values()):
            players = {
                color: (p if isinstance(p, HumanPlayer) else Announced(p))
                for color, p in players.items()
            }

        if args.pause:
            players = {
                color: (p if isinstance(p, HumanPlayer) else Paused(p))
                for color, p in players.items()
            }

        extra = {}

        if args.resume:
            from foursight.resume import melee_compact_moves, replay

            try:
                found = melee_compact_moves(
                    open(args.resume, encoding="utf-8-sig").read())

                if not found:
                    raise ValueError("the file has no moves in it")

                before = replay(
                    found, walking_king_random=not args.manual_walking_king)
            except ValueError as error:
                raise SystemExit(f"cannot resume from {args.resume}: {error}")

            if before.over:
                raise SystemExit("that game is already over")

            extra = dict(game=before.game, points=dict(before.points),
                         ply=before.ply, notation=list(before.notation))
            print(f"resuming after {before.ply} plies; "
                  f"{before.turn.name.title()} to move")

        started = time.perf_counter()
        outcome = play_game(
            players, time_control, max_plies=args.max_plies,
            walking_king_random=not args.manual_walking_king, **extra,
        )
        elapsed = time.perf_counter() - started

        for player in players.values():
            if hasattr(player, "close"):
                player.close()

        path = os.path.join(args.pgn_dir, f"game_{game_number}.pgn")

        with open(path, "w", encoding="utf-8") as f:
            f.write(outcome.pgn(game_id=game_number))

        print(f"game {game_number}: {describe(outcome)} | {elapsed:.1f}s -> {path}")


if __name__ == "__main__":
    main()