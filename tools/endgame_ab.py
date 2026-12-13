"""
Head to head between two engine specs from ENDGAME positions of real games.

Every start is the first position of a real game (data/games) that counts
as an endgame (two players left, or six or fewer pieces above pawns among
the players still in). The seats still in the game are shared between the
two specs, and every start is played twice with the specs swapped, so the
position and the seat cancel out. The measure is the points each side
gained from the start and, since 2026-11-22, the final place (the ranking by
points over all four colours; it is what the bot aims at, and shorter games
gain fewer points but not worse places),
averaged over the positions, with a standard error over positions.

    py tools/endgame_ab.py "placement:auto:mt0.5" "placement:auto:mt2" --positions 30
    py tools/endgame_ab.py A B --positions 40 --max-plies 200 --processes 2
    py tools/endgame_ab.py A B --positions 40 --save eg_games    (keeps every game)

--save DIR writes each game as eg_<date>_<time>_<n>.txt: the real game up to
the endgame start, then the bot's moves, so the file replays from the first
move (tools/explain.py, foursight.replay). The header says which real game
and entry the endgame started at (EndgameStart, ContinuesAtEntry), the
sides are named "A <spec>" / "B <spec>", and the per-move search log is
included.

The second spec above has four times the thinking time: how much do the
endgames gain from one more ply? Games from a real position are much
shorter than whole games, so a test of this kind needs far fewer hours.
"""

import argparse
import glob
import math
import multiprocessing
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import depth_profile as dp  # noqa: E402
import tactic_suite as t  # noqa: E402
import twoplayer_survey as ts  # noqa: E402
from foursight.arena import play_game  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.clock import TimeControl  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.replay import entries  # noqa: E402
from foursight.scoring import ScoringRules  # noqa: E402


def starts(count, seed, two=False, cuttable=False):
    """[(path, entries played)]: the first endgame position of count games."""
    rng = random.Random(seed)
    paths = sorted(glob.glob("data/games/game_*.txt"))
    rng.shuffle(paths)
    found = []

    for path in paths:
        text = open(path, encoding="utf-8").read()
        ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))

        for n, phase in dp.candidates(path):
            if phase != "endgame" and not two:
                continue

            match = t.prefix(ents, n)

            if two:
                # exactly two players, no walking king (and, for cuttable,
                # the two totals sum to -3: where root pruning can fire)
                if (len(match.game.active_players) != 2 or match.game.walking
                        or (cuttable and not ts.cuttable(match))):
                    continue

            if (not match.over and len(match.game.active_players) >= 2
                    and match.turn in match.game.active_players
                    and match.turn not in match.walking
                    # decided: someone can already claim a win that pays
                    # (the game ends within a ply or two, whatever the bots do)
                    and not any(match.worth_claiming(c)
                                for c in match.game.active_players)):
                found.append((path, n))
                break

        if len(found) >= count:
            break

    return found


def who_moved(flat, n):
    """Lines "; ply colour move" for a saved game. Once a player is out the
    rounds of four no longer line up with the colours, so this says who made
    each move, where the bot's part starts, and when players fall out."""
    match = t.Match(walking_king_random=False)
    out = []

    for i, entry in enumerate(flat):
        who = match.turn

        if entry in ("R", "S", "#"):
            out.append(f"; {i + 1:4d} {who.name:6s} {entry}")
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R") and len(entry) > 1
        token = entry[:-1] if flagged or resigned else entry
        before = set(match.game.active_players)
        walking = who in match.walking

        if flagged:
            match.flag(who)

        if token:
            match.play(t.parse_move(match, token))

        if resigned and not match.over:
            match.resign(who)

        note = []
        if i == n:
            out.append(f"; ---- the bot's play starts here (entry {n + 1}) ----")
        if walking or (who in match.walking and not flagged):
            note.append("walking king")
        gone = before - set(match.game.active_players)
        if gone:
            note.append("out: " + ", ".join(c.name for c in gone))
        out.append(f"; {i + 1:4d} {who.name:6s} {entry}"
                   + (f"   [{'; '.join(note)}]" if note else ""))

    return out


def play_one(job):
    spec_a, spec_b, path, n, flip, time_text, max_plies, game_no, save = job
    text = open(path, encoding="utf-8").read()
    ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
    match0 = t.prefix(ents, n)
    game = match0.game
    alive = list(game.active_players)
    # the points of the real game: the Match keeps all of them; game.points
    # misses the checkmate and other bonuses (until 2026-11-27 the A/B
    # started 106 of 115 positions with 20 or more points missing)
    start = dict(match0.points)
    # the alive seats in turn order alternate A, B, ... (swapped when flip)
    order = sorted(alive, key=lambda c: ((c.value - game.turn.value) % 4))
    side = {c: (i + flip) % 2 for i, c in enumerate(order)}
    players = {}

    for color in Color:
        spec = spec_b if side.get(color, 0) else spec_a
        players[color] = make_factory(spec)(game_no * 10 + color.value)

    control = (None if time_text == "none"
               else TimeControl.parse(time_text.replace("+", "|")))
    # with a clock the budget goes by the ply, so start at the real one
    first = n if control is not None else 0
    outcome = play_game(players, control, ScoringRules(), first + max_plies,
                        game=game, ply=first, points=start,
                        clock=time.process_time if control else time.perf_counter)
    pts = outcome.result.points

    if save:
        folder, tag = save
        os.makedirs(folder, exist_ok=True)
        names = {c: f"{'AB'[side.get(c, 0)]} {spec_b if side.get(c, 0) else spec_a}"
                 for c in Color}
        text = outcome.pgn(names=names, game_id=f"eg.{tag}.{game_no + 1}")
        head, _, body = text.partition("\n\n")
        extra = (f'[EndgameStart "{os.path.basename(path)}@{n}"]\n'
                 f'[ContinuesAtEntry "{n}"]')
        flat = ents[:n] + entries(body)
        rounds = [f"{k + 1}. " + " .. ".join(flat[4 * k:4 * k + 4])
                  for k in range((len(flat) + 3) // 4)]
        file = os.path.join(folder, f"eg_{tag}_{game_no + 1}.txt")

        with open(file, "w", encoding="utf-8") as f:
            f.write(head + "\n" + extra + "\n\n" + "\n".join(rounds) + "\n\n"
                    + "; Who moved (a round has fewer than four moves once a\n"
                    + "; player is out, so the columns above do not line up with\n"
                    + "; the colours after that):\n"
                    + "\n".join(who_moved(flat, n)) + "\n")

    gain = {c: pts[c] - start[c] for c in alive}
    # final places: the ranking by points over all four colours, ties share
    place = {c: 1 + sum(pts[d] > pts[c] for d in Color)
             + sum(pts[d] == pts[c] for d in Color if d is not c) / 2
             for c in alive}
    pa = [place[c] for c in alive if side[c] == 0]
    pb = [place[c] for c in alive if side[c] == 1]
    a = [gain[c] for c in alive if side[c] == 0]
    b = [gain[c] for c in alive if side[c] == 1]

    # opponent-model counters (spec token oppm): per side, rescored / fell back
    used = {0: [0, 0], 1: [0, 0]}

    for c, player in players.items():
        if c in alive:
            sd = side[c]
            used[sd][0] += getattr(player, "oppm_calls", 0)
            used[sd][1] += getattr(player, "oppm_fallbacks", 0)

    for player in players.values():
        close = getattr(player, "close", None)

        if close:
            close()

    return (os.path.basename(path), n, flip, len(alive),
            sum(a) / len(a) if a else None, sum(b) / len(b) if b else None,
            outcome.result.plies - first,
            sum(pa) / len(pa) if pa else None, sum(pb) / len(pb) if pb else None,
            used)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--positions", type=int, default=30)
    ap.add_argument("--time", default="none",
                    help="the clock each player has when the endgame starts, "
                         "e.g. 40s or 1+1 (with a clock the game starts at "
                         "its real ply, so the budget formula acts as it "
                         "would late in a game); none = fixed time per move "
                         "(mtX in the spec)")
    ap.add_argument("--max-plies", type=int, default=160)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stall", type=int, default=1800,
                    help="stop waiting when no game has finished for this many "
                         "seconds (a worker died); the finished games are used")
    ap.add_argument("--two-player", action="store_true",
                    help="starts with exactly two players left (no walking "
                         "king): the positions two-player root pruning is for")
    ap.add_argument("--cuttable", action="store_true",
                    help="with --two-player: only starts whose two totals sum "
                         "to -3, where the cutoff can fire at all")
    ap.add_argument("--save", metavar="DIR", default=None,
                    help="write every game here (see above)")
    ap.add_argument("--allow-python", action="store_true",
                    help="run even if the native library lacks a feature a spec needs")
    args = ap.parse_args()
    from foursight import native as _native
    _native.require_current_library([args.a, args.b], args.allow_python)

    found = starts(args.positions, args.seed, args.two_player,
                   args.cuttable and args.two_player)
    jobs = []
    save = (args.save, time.strftime("%Y%m%d_%H%M%S")) if args.save else None

    for i, (path, n) in enumerate(found):
        for flip in (0, 1):
            jobs.append((args.a, args.b, path, n, flip, args.time,
                         args.max_plies, i * 2 + flip, save))

    print(f"{len(found)} endgame starts, {len(jobs)} games: A {args.a}  "
          f"B {args.b}", flush=True)
    from foursight.version import describe

    print(f"build: {describe()}  seed {args.seed}  time {args.time}  "
          f"max-plies {args.max_plies}", flush=True)
    started = time.time()
    per = {}

    with Pool(args.processes) as pool:
        results = pool.imap_unordered(play_one, jobs)

        def rows():
            # A worker that dies (the library ran out of memory, say) takes
            # its game with it, and the pool then waits for that game for
            # ever. No result for --stall seconds: stop and use what is in.
            while True:
                try:
                    yield results.next(timeout=args.stall)
                except StopIteration:
                    return
                except multiprocessing.TimeoutError:
                    print(f"no game finished for {args.stall} s: a worker "
                          "probably died; the games that are in are used",
                          flush=True)
                    return

        totals = {0: [0, 0], 1: [0, 0]}

        for done, row in enumerate(rows(), 1):
            name, n, flip, alive, a, b, plies, pa, pb, used = row
            for sd in (0, 1):
                totals[sd][0] += used[sd][0]
                totals[sd][1] += used[sd][1]
            per.setdefault((name, n), []).append((a, b, pa, pb))
            print(f"game {done}/{len(jobs)}: {name}@{n} ({alive} in, {plies} "
                  f"plies) A {a:+.1f}  B {b:+.1f}  place A {pa:.1f} B {pb:.1f}"
                  f"  ({time.time() - started:.0f}s)", flush=True)

    for sd, name in ((0, "A"), (1, "B")):
        calls, fell = totals[sd]

        if calls + fell:
            print(f"{name}: opponent-model rescoring ran in {calls} of "
                  f"{calls + fell} attempted decisions "
                  f"({100.0 * calls / (calls + fell):.0f}%), fell back in {fell}")

    diffs = []     # per position: B minus A points gained, over both swaps

    place_diffs = []   # the same in final places (what the bot aims at)

    lost = [key for key, rows in per.items() if len(rows) < 2]

    if lost:
        print(f"{len(lost)} start(s) with only one of the two seatings "
              f"finished are left out: {lost}", flush=True)

    for key, rows in per.items():
        if len(rows) < 2:
            continue                  # the swap is what cancels the seat

        d = [b - a for a, b, _pa, _pb in rows
             if a is not None and b is not None]
        e = [pb - pa for _a, _b, pa, pb in rows
             if pa is not None and pb is not None]

        if d:
            diffs.append(sum(d) / len(d))
            place_diffs.append(sum(e) / len(e))

    k = len(diffs)

    if k < 2:
        return

    mean = sum(diffs) / k
    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (k - 1))
    se = sd / math.sqrt(k)
    print(f"\n{k} positions: B minus A points gained {mean:+.2f} +/- {se:.2f} "
          f"(z {mean / se if se else 0:+.2f}); B better in "
          f"{sum(x > 0 for x in diffs)}, A better in {sum(x < 0 for x in diffs)}, "
          f"level in {sum(x == 0 for x in diffs)}")
    pm = sum(place_diffs) / k
    psd = math.sqrt(sum((x - pm) ** 2 for x in place_diffs) / (k - 1))
    pse = psd / math.sqrt(k)
    print(f"{k} positions: B minus A final place {pm:+.3f} +/- {pse:.3f} "
          f"(z {pm / pse if pse else 0:+.2f}; negative = B better); B better "
          f"in {sum(x < 0 for x in place_diffs)}, A better in "
          f"{sum(x > 0 for x in place_diffs)}, level in "
          f"{sum(x == 0 for x in place_diffs)}")


if __name__ == "__main__":
    main()
