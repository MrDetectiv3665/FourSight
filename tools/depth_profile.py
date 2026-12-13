"""
How deep does the timed bot search, by game phase?

Positions are taken from the real games (data/games), classified as
opening / middlegame / endgame, and searched by `placement:auto` with a
fixed time per move. Reports, per phase and time per move: median depth
reached, nodes per second and legal-move count.

    python tools/depth_profile.py --per-phase 40 --times 0.5,2,6 --jobs 2
    python tools/depth_profile.py --spec placement:auto:noqevade --per-phase 20

Phase: opening = fewer than 40 plies; endgame = two players or fewer left,
or six or fewer pieces above pawns among the players still in; the rest is
middlegame. Time per move is real wall time; budgets that the clock formula
gives are listed at the end for 4+0 and 10+0 (see foursight.arena.move_budget).
"""

import argparse
import glob
import multiprocessing
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tactic_suite as t  # noqa: E402
from foursight.arena import move_budget  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.pieces import PieceType  # noqa: E402
from foursight.replay import entries, replay  # noqa: E402

PHASES = ("opening", "middlegame", "endgame")


def phase_of(match):
    game = match.game
    active = game.active_players

    if match.ply < 40:
        return "opening"

    heavy = sum(
        1 for p in game.board.pieces()
        if not p.zombie and p.color in active
        and p.type not in (PieceType.KING, PieceType.PAWN))

    return "endgame" if len(active) <= 2 or heavy <= 6 else "middlegame"


def candidates(path):
    """[(entries_played, phase)] for every 6th position of a game."""
    text = open(path, encoding="utf-8").read()
    body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
    seen = []
    count = [0]

    def on_entry(number, entry, match):
        count[0] += 1

        if count[0] % 6 == 0 and not match.over and match.game.active_players:
            seen.append((count[0], phase_of(match)))

    replay(body, on_entry=on_entry)

    return seen


def work(job):
    path, count, phase, spec, times = job
    text = open(path, encoding="utf-8").read()
    ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
    out = []

    for seconds in times:
        match = t.prefix(ents, count)

        if match.over or match.turn not in match.game.active_players \
                or match.turn in match.walking:
            return []

        legal = len(match.legal_moves())
        bot = make_factory(f"{spec}:mt{seconds}")(1)
        bot.choose(match, None)
        info = bot.last_search or {}
        out.append({"phase": phase, "seconds": seconds, "legal": legal,
                    "depth": info.get("depth", 0),
                    "nodes": info.get("nodes", 0),
                    "used": info.get("seconds", 0.0) or 1e-9,
                    "fallback": bool(info.get("fallback"))})

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="placement:auto")
    ap.add_argument("--per-phase", type=int, default=30)
    ap.add_argument("--times", default="0.5,2,6")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    times = [float(x) for x in args.times.split(",")]
    rng = random.Random(args.seed)

    pool = {p: [] for p in PHASES}

    for path in sorted(glob.glob("data/games/game_*.txt")):
        for count, phase in candidates(path):
            pool[phase].append((path, count))

    jobs = []

    for phase in PHASES:
        rng.shuffle(pool[phase])
        jobs += [(p, c, phase, args.spec, times)
                 for p, c in pool[phase][:args.per_phase]]

    print(f"{len(jobs)} positions ({', '.join(f'{p} {min(len(pool[p]), args.per_phase)}' for p in PHASES)}),"
          f" spec {args.spec}", flush=True)

    with multiprocessing.Pool(args.jobs) as pl:
        rows = [r for part in pl.imap_unordered(work, jobs) for r in part]

    print("\nphase       time/move   n   median depth  p25-p75   depth<=1   "
          "nodes/s (median)   legal moves (median)")

    for phase in PHASES:
        for seconds in times:
            sel = [r for r in rows if r["phase"] == phase and r["seconds"] == seconds]

            if not sel:
                continue

            d = sorted(r["depth"] for r in sel)
            n = len(d)
            nps = statistics.median(r["nodes"] / r["used"] for r in sel)
            leg = statistics.median(r["legal"] for r in sel)
            print(f"{phase:11s} {seconds:7.1f}s {n:4d}   {d[n//2]:8d}     "
                  f"{d[n//4]}-{d[3*n//4]}     {sum(x <= 1 for x in d)/n:6.0%}"
                  f"     {nps:12,.0f}     {leg:8.0f}")

    print("\nBudget the clock formula gives (len60, 1.0x factor), by own moves played:")

    for label, base, inc in (("4+0", 240, 0), ("10+0", 600, 0), ("5+2", 300, 2)):
        row = []

        for played in (0, 10, 25, 40, 60):
            # assume half the clock is left by then (the bot leaves about half unused)
            remaining = base * max(0.25, 1 - played / 70)
            row.append(f"{played}: {move_budget(remaining, inc, played, 60, 24):.1f}s")

        print(f"  {label:5s} " + "   ".join(row))


if __name__ == "__main__":
    main()
