"""
Arena and bracket tournaments between bots, games running at the same time.

  py tools/arena.py --all --minutes 30 --time 1+7
      every personality plus random and greedy (and the extra bots in
      --players) play for 30 minutes. Whenever four are free they start a
      game; 5 arena points for first, 3 for second, 1 for third, 0 for last.

  py tools/arena.py --players vulture,minimax,snowball,placement:auto,hunter --minutes 10
      only these bots (at least four).

  py tools/arena.py --all --players placement:auto,placement:auto:tm2,placement:auto:save
      with --all and at least --anchor-min (3) bots whose name starts with
      --anchor (placement), every game includes at least one of them; "--anchor ''"
      turns it off.

  py tools/arena.py --all --bracket 16 --time 1+1
      a random 16-bot bracket (8, 16 or 32): top 2 / top 1 / final as in the
      notes. Bots are drawn from the list at random.

--concurrency N   games at the same time (default: number of CPU cores)
--reuse           a bot may play in several games at the same time, so a small
                  pool keeps every core busy (four bots, --concurrency 4: all
                  four play in all four games). Without it a bot is in one
                  game at a time and four bots mean one game at a time.
--abort           when the arena time is up, stop games still running (they
                  score nothing). The default is to play them to the end.
--time TC         time control, e.g. 1+7, 10 min, 30 sec (default 1+7)
--max-plies N     stop a game after N plies (default 400)
--seed N          seed for the draw of opponents and seats
--arenas-dir DIR  where arenas are kept (default: the "arenas" folder of the
                  project). Arena N saves its games as
                      DIR/games_arena_N/arena_N_game_M.pgn
                  and what is printed (the game lines, the results and the
                  new ratings) as
                      DIR/arena_summaries/arena_N_summary.txt
                  N is one more than the highest arena already there
                  (games_arena_N folder or arena_N_summary.txt). Brackets use
                  games_bracket_N and bracket_N_summary.txt.
--pgn-dir DIR     put the games straight into DIR instead (flat, no folders
                  per arena; the summary still goes to arena_summaries)
--ratings FILE    Glicko ratings (start 1500, RD 120) updated after every game
                  (default ratings.json); --no-ratings leaves them alone
Bots with ":par" are not allowed here: the games themselves are the
parallelism.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.personalities import REGISTRY  # noqa: E402
from foursight.ratings import RatingBook  # noqa: E402
from foursight.tournament import run_arena, run_bracket  # noqa: E402


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def next_number(arenas_dir, kind):
    """One more than the highest `kind` number (arena or bracket) that
    already has a games_<kind>_N folder or a <kind>_N_summary.txt."""
    highest = 0
    places = (
        (arenas_dir, "games_" + kind + "_", ""),
        (os.path.join(arenas_dir, "arena_summaries"), kind + "_", "_summary.txt"),
    )

    for folder, prefix, suffix in places:
        if not os.path.isdir(folder):
            continue

        for name in os.listdir(folder):
            if name.startswith(prefix) and name.endswith(suffix):
                middle = name[len(prefix):len(name) - len(suffix)]

                if middle.isdigit():
                    highest = max(highest, int(middle))

    return highest + 1


class Summary:
    """Prints a line and appends it to the summary file at once."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.file = open(path, "w", encoding="utf-8")

    def say(self, text=""):
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--players", default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--time", default="1+7")
    parser.add_argument("--concurrency", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--abort", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--bracket", type=int, default=None)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arenas-dir", default=os.path.join(PROJECT, "arenas"))
    parser.add_argument("--pgn-dir", default=None)
    parser.add_argument("--ratings", default="ratings.json")
    parser.add_argument("--no-ratings", action="store_true")
    parser.add_argument("--anchor", default="placement",
                        help="with --all: every game includes at least one "
                             "bot whose name starts with this, once there "
                             "are --anchor-min of them (\"\" turns it off)")
    parser.add_argument("--anchor-min", type=int, default=3)
    parser.add_argument("--warmup", type=float, default=None, metavar="SECONDS",
                        help="every worker process first searches recorded "
                             "positions this long, so PyPy's JIT is warm "
                             "(default 0: measured to make no difference)")
    args = parser.parse_args()

    from foursight.warmup import default_seconds

    os.environ["FOURSIGHT_WARMUP"] = str(
        default_seconds() if args.warmup is None else args.warmup)

    specs = [s.strip() for s in args.players.split(",") if s.strip()]

    if args.all:
        specs = list(REGISTRY) + ["random", "greedy"] + specs

    if len(specs) < 4:
        raise SystemExit("need at least four bots: --all or --players a,b,c,d")

    if any(":par" in s or s.endswith(":par") for s in specs):
        raise SystemExit("':par' is not allowed in an arena (games already "
                         "run in parallel)")

    book = None if args.no_ratings else RatingBook.load(args.ratings)
    kind = "bracket" if args.bracket else "arena"
    number = next_number(args.arenas_dir, kind)
    games_dir = args.pgn_dir or os.path.join(
        args.arenas_dir, f"games_{kind}_{number}"
    )
    os.makedirs(games_dir, exist_ok=True)
    summary = Summary(os.path.join(
        args.arenas_dir, "arena_summaries", f"{kind}_{number}_summary.txt"
    ))
    from foursight.version import describe

    summary.say(f"{kind} {number}: {len(specs)} bots, time {args.time}, "
                f"games in {games_dir}")
    summary.say(f"build: {describe()}")
    summary.say()

    def save(count, result):
        path = os.path.join(games_dir, f"{kind}_{number}_game_{count}.pgn")

        with open(path, "w", encoding="utf-8") as f:
            f.write(result["pgn"])

        places = "  ".join(f"{n} {p:g}" for n, p in result["places"].items())
        summary.say(f"game {count}: {result['reason']}, {result['plies']} "
                    f"plies | {places}")

    if args.bracket:
        outcome = run_bracket(
            specs, args.bracket, args.time, args.concurrency, args.max_plies,
            args.seed, book=book, on_game=save,
        )
        summary.say(f"\nChampion: {outcome['champion']}")

        for i, games in enumerate(outcome["rounds"], 1):
            summary.say(f"round {i}: {len(games)} game(s)")
    else:
        anchored = (
            args.all and args.anchor
            and sum(1 for sp in specs if sp.startswith(args.anchor))
            >= args.anchor_min
        )

        if anchored:
            summary.say(f"every game includes at least one '{args.anchor}*' bot")

        result = run_arena(
            specs, args.time, args.minutes, args.concurrency, args.abort,
            args.max_plies, args.seed, book=book, on_game=save,
            anchor_prefix=args.anchor if anchored else None,
            reuse=args.reuse,
        )
        summary.say()
        summary.say(result.format())
        depths = result.depth_report()

        if depths:
            summary.say("\nSearch depth reached (timed searches):")
            summary.say(depths)

        if result.aborted:
            summary.say(f"\n{result.aborted} game(s) aborted at the end "
                        "(no points)")

    if book is not None:
        book.save()
        summary.say(f"\nRatings ({args.ratings}):")
        summary.say(book.format_leaderboard())

    summary.close()
    print(f"\nSummary saved to {summary.path}")


if __name__ == "__main__":
    main()
