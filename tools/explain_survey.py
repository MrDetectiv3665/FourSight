"""
Survey of what the engine's played moves leave behind, over recorded games
in which the engine played (no search is run: it looks at the moves as they
were played).

    python tools/explain_survey.py data/arena_games/fixed_depth
    python tools/explain_survey.py data/arena_games --worst 15

For every move of a player whose name starts with "placement" it records,
with the same facts tools/explain.py shows:
  exposed    material of its own that an opponent could take at a profit
             right after the move (blunders.exchange_loss), as the largest
             single loss, and how often that is 3 or more
  lost       material it actually lost before its next turn (from the game)
  missed     a free capture (a piece worth 3+ that can be taken legally by a
             piece that nobody can then take at all) was available, the
             move did not win at least that many points, and the player had
             nothing of its own at stake that was worth more
  avoidable  of the exposed>=3 moves, how many had another legal move that left
             at least 3 less exposed (so it was not a fork or a forced loss)
Moves made while in check are left out. A move that gives check or mate is
not counted as 'missed'. Moves are grouped by whether the bot's spec has the attacked-piece rule
(pass --default-save for arenas played after it became the default).
Read it as a count of events, not a verdict: the quiet move may have been
right for reasons a one-round look cannot see. --worst lists the largest
exposures so that tools/explain.py can be pointed at them.
"""

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import explain as ex  # noqa: E402
import tactic_suite as ts  # noqa: E402
from foursight.blunders import exchange_loss  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.placement import PlacementParams  # noqa: E402
from foursight.replay import entries, replay  # noqa: E402

PARAMS = PlacementParams()
HEAD = re.compile(r'^\[(Red|Blue|Yellow|Green) "(.*)"\]$', re.M)


def has_save(spec, in_the_fixed_set):
    parts = spec.split(":")

    if "nosave" in parts:
        return False

    if "save" in parts or "saveall" in parts:
        return True

    # placement:auto got the rule as its default only after the arena
    # files outside fixed_depth were played
    return False if not in_the_fixed_set else (len(parts) > 1 and parts[1] == "auto")


def survey_game(path, fixed):
    text = open(path, encoding="utf-8").read()
    # engine_ab.py games name the sides "A <spec>" / "B <spec>"
    names = {Color[c.upper()]: re.sub(r"^[AB] (?=placement)", "", n)
             for c, n in HEAD.findall(text)}
    body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
    rows = []
    state = {"next": Color.RED, "before": None, "pending": {}, "n": 0}

    def snapshot(match):
        who = match.turn
        game = match.game

        if who not in game.active_players:
            return None

        f = ex.facts(game, who, PARAMS)
        # a free capture: a live piece worth 3+ that can be taken legally
        # and whose taker is then not attackable at a profit
        free = []

        for m in match.legal_moves():
            cp = m.captured_piece

            if cp is None or cp.zombie or game.capture_points.get(cp.type, 0) < 3:
                continue

            game.make_move(m)
            try:
                # truly free: nobody can take the capturing piece at all
                # (an even trade, bishop for rook, is not free)
                safe = not any(
                    ex.attackers_of(game.board, m.to_square, c)
                    for c in game.active_players if c is not who)
            finally:
                game.undo_move()

            if safe:
                free.append((ex.pname(cp), game.capture_points[cp.type]))

        return {"who": who, "facts": f, "free": free,
                "points": game.points[who]}

    def on_entry(number, entry, match):
        mover = state["next"]
        before = state["before"]
        state["next"] = match.turn

        # a move by a placement bot, just played
        if before is not None and before["who"] is mover \
                and names.get(mover, "").startswith("placement"):
            f = ex.facts(match.game, mover, PARAMS) \
                if mover in match.game.active_players else None

            if f is not None:
                gained = match.points[mover] - before["points"]
                top_free = max((g for _, g in before["free"]), default=0)
                exposed = max(0, max((l for _, l in f["exposed"]), default=0) - gained)
                state["pending"][mover] = {
                    "game": os.path.basename(path), "path": path, "ply": number,
                    "spec": names[mover], "move": entry,
                    "save": has_save(names[mover], fixed),
                    "exposed": exposed, "after_material": f["material"],
                    "points_before": before["points"],
                    "free": top_free,
                    "forced": before["facts"]["in_check"],
                    "check_move": any(ch in entry for ch in "+#"),
                    "missed": bool(top_free and gained < top_free
                                   and not any(ch in entry for ch in "+#")
                                   and max((l for _, l in before["facts"]["exposed"]),
                                           default=0) < top_free),
                    "flight": f["king_free"],
                }

        nxt = snapshot(match)
        state["before"] = nxt

        # round bookkeeping: the player to move again has seen the replies
        if nxt is not None and nxt["who"] in state["pending"]:
            row = state["pending"].pop(nxt["who"])
            took = nxt["facts"]["points"][nxt["who"]] - row["points_before"]
            row["lost"] = max(0.0, row["after_material"] - nxt["facts"]["material"] - took)
            rows.append(row)

    try:
        replay(body, on_entry=on_entry)
    except ValueError as e:
        # e.g. a trailing S/R entry the replay does not accept: keep the
        # moves read so far instead of dropping the whole game
        print(f"note: {os.path.basename(path)} read only up to the point "
              f"where replay stopped ({e})")

    return rows


def strip(text):
    return text.rstrip("TR").replace("+", "").replace("#", "")


def diagnose(rows, args, cache):
    """For each avoidable exposure: what the current engine picks at
    --depth, whether that leaves the same exposure, and how it scores the
    move that was played. Tells apart 'the engine would not play this'
    (the bot in the game probably had less time or depth) from 'the engine
    itself plays this' (the search or evaluation prefers it)."""
    want = [r for r in rows if r["avoidable"]
            and (args.group == "all" or (args.group == "with") == r["save"])]
    print(f"\nDiagnosis of {len(want)} avoidable exposures "
          f"(engine: depth {args.depth}, attacked-piece rule on):")
    same = differs = 0

    for r in sorted(want, key=lambda r: (-r["exposed"], r["game"], r["ply"])):
        m = ts.prefix(cache[r["path"]], r["ply"] - 1)
        who = m.turn
        bot = ex.make(args.depth, True)
        moves = sorted(m.legal_moves(), key=lambda x: tuple(ts.key_of(x)))
        bot._prepare(m)
        scores = bot._root_scores(m.game, moves, args.depth)
        top = max(range(len(moves)), key=lambda j: scores[j])
        played = next((j for j, mv in enumerate(moves)
                       if strip(ex.label(m, mv)) == strip(r["move"])), None)

        def left(mv):
            m.game.make_move(mv)
            try:
                return max(0, ts.exposed_loss(m.game, who) - ts.captured_value(mv))
            finally:
                m.game.undo_move()

        pick = ex.label(m, moves[top])
        verdict = "same move" if played == top else "different move"
        same += played == top
        differs += played != top
        cost = f"{scores[top] - scores[played]:.2f}" if played is not None else "?"
        print(f"  {r['game']:22s} ply {r['ply']:4d} {r['spec'][:34]:34s} "
              f"played {r['move']:10s} (leaves {r['exposed']})  engine: {pick:10s}"
              f" (leaves {left(moves[top])})  cost of played {cost}  [{verdict}]")

    print(f"  -> the engine plays the same move in {same}, a different one in {differs}.")

    if args.compare:
        compare(want, args, cache)


def compare(want, args, cache):
    """Run each --compare spec on every avoidable exposure (depth --depth,
    that spec's own settings) and count what its pick leaves behind."""
    from foursight.botspecs import make_factory

    specs = [s for s in args.compare.split(",") if s]
    print(f"\nComparison on the {len(want)} avoidable exposures (depth "
          f"{args.depth}; 'fixed' = the pick leaves under 3 exposed, "
          f"'same' = it is the move that was played):")
    totals = {s: [0, 0, 0.0] for s in specs}
    unfixed = {s: [] for s in specs}

    for r in want:
        m = ts.prefix(cache[r["path"]], r["ply"] - 1)
        who = m.turn
        moves = sorted(m.legal_moves(), key=lambda x: tuple(ts.key_of(x)))

        for spec in specs:
            bot = make_factory(spec)(1)
            bot._prepare(m)
            scores = bot._root_scores(m.game, moves, args.depth)
            top = max(range(len(moves)), key=lambda j: scores[j])
            mv = moves[top]
            m.game.make_move(mv)

            try:
                left = max(0, ts.exposed_loss(m.game, who) - ts.captured_value(mv))
            finally:
                m.game.undo_move()

            totals[spec][0] += left < 3
            totals[spec][1] += strip(ex.label(m, mv)) == strip(r["move"])
            totals[spec][2] += left

            if left >= 3:
                unfixed[spec].append(
                    f"{r['game']:14s} ply {r['ply']:4d} played "
                    f"{r['move']:9s} engine {ex.label(m, mv):9s} leaves {left}"
                    f" (check-giving: {'+' in r['move']})")

    if args.unfixed:
        for spec, lines in unfixed.items():
            print(f"\nStill leaving 3 or more with {spec} ({len(lines)}):")

            for line in lines:
                print("  " + line)

    for spec, (fixed, same, left) in totals.items():
        n = max(len(want), 1)
        print(f"  {spec:50s} fixed {fixed:3d}/{len(want)}  same as played "
              f"{same:3d}  average left exposed {left / n:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("--worst", type=int, default=10)
    ap.add_argument("--diagnose", action="store_true",
                    help="run the engine on each avoidable exposure and say "
                         "what it would have played")
    ap.add_argument("--group", choices=("with", "without", "all"), default="with",
                    help="which bots --diagnose looks at (default: the ones "
                         "with the attacked-piece rule)")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--compare", default="",
                    help="with --diagnose: comma-separated bot specs to run "
                         "on every avoidable exposure, e.g. "
                         "placement:auto,placement:auto:qevade")
    ap.add_argument("--unfixed", action="store_true",
                    help="with --compare: list the exposures each spec "
                         "still leaves behind")
    ap.add_argument("--default-save", action="store_true",
                    help="the games were played after the attacked-piece rule "
                         "became the default for placement:auto (arena 18 on): "
                         "a plain placement:auto then counts as having it")
    args = ap.parse_args()
    fixed = (os.path.basename(os.path.normpath(args.folder)) == "fixed_depth"
             or args.default_save)
    paths = sorted(glob.glob(os.path.join(args.folder, "*.pgn"))
                   + glob.glob(os.path.join(args.folder, "*.txt")))
    paths = [p for p in paths if not p.endswith(("summary.txt", "README.md"))]
    rows = []

    for p in paths:
        try:
            got = survey_game(p, fixed)
        except Exception as e:  # a recorded game the replay cannot play
            print(f"skipped {os.path.basename(p)}: {e}")
            continue

        rows.extend(got)

    # for each large exposure: could another legal move have left much less?
    cache = {}

    for r in rows:
        r["avoidable"] = None

        if r["exposed"] < 3:
            continue

        text = cache.get(r["path"])

        if text is None:
            raw = open(r["path"], encoding="utf-8").read()
            text = cache[r["path"]] = entries(
                "\n".join(l for l in raw.splitlines() if l[:1].isdigit()))

        m = ts.prefix(text, r["ply"] - 1)
        who = m.turn
        best_alt = None

        for mv in m.legal_moves():
            m.game.make_move(mv)
            try:
                left = max(0, ts.exposed_loss(m.game, who) - ts.captured_value(mv))
            finally:
                m.game.undo_move()

            best_alt = left if best_alt is None else min(best_alt, left)

        r["avoidable"] = best_alt is not None and best_alt <= r["exposed"] - 3
        r["best_alt"] = best_alt

    groups = defaultdict(list)

    forced = sum(1 for r in rows if r["forced"])
    rows = [r for r in rows if not r["forced"]]

    for r in rows:
        groups["with the attacked-piece rule" if r["save"] else "without it"].append(r)

    print(f"{len(paths)} games, {len(rows) + forced} moves by placement bots "
          f"({forced} made while in check are left out: the reply was forced)\n")
    print(f"{'group':32s}{'moves':>7s}{'exposed>0':>13s}{'exposed>=3':>14s}"
          f"{'lost>=3':>13s}{'avoidable':>11s}{'free cap.':>11s}{'missed':>8s}")

    for name, rs in sorted(groups.items()):
        n = len(rs)

        def pct(k):
            return f"{k} ({100 * k / n:.0f}%)"

        print(f"{name:32s}{n:7d}{pct(sum(r['exposed'] > 0 for r in rs)):>13s}"
              f"{pct(sum(r['exposed'] >= 3 for r in rs)):>14s}"
              f"{pct(sum(r['lost'] >= 3 for r in rs)):>13s}"
              f"{sum(1 for r in rs if r['avoidable']):>11d}"
              f"{sum(1 for r in rs if r['free']):>11d}"
              f"{sum(1 for r in rs if r['missed']):>8d}")

    avoid = [r for r in rows if r["avoidable"]]

    if rows:
        big = [r for r in rows if r["exposed"] >= 3]
        print(f"\nCheck-giving moves: {100 * sum(r['check_move'] for r in rows) / len(rows):.1f}% of all "
              f"moves, {100 * sum(r['check_move'] for r in big) / max(1, len(big)):.1f}% of moves "
              f"leaving 3+ exposed ({len(big)}), "
              f"{100 * sum(r['check_move'] for r in avoid) / max(1, len(avoid)):.1f}% of the avoidable "
              f"ones ({len(avoid)}).")

    print(f"\nAvoidable exposures, largest first (explain with: "
          f"python tools/explain.py <game> --ply N):")


    for r in sorted(avoid, key=lambda r: (-r["exposed"], -r["lost"]))[: args.worst]:
        print(f"  {r['game']:24s} ply {r['ply']:4d}  exposed {r['exposed']:2d} "
              f"(best alternative {r['best_alt']})  lost {r['lost']:.0f}  "
              f"{r['move']:12s}  {r['spec']}")

    if args.diagnose:
        diagnose(rows, args, cache)

    print("\nFree captures that were not taken (a hanging piece worth 3+):")

    for r in [r for r in rows if r["missed"]][: args.worst]:
        print(f"  {r['game']:24s} ply {r['ply']:4d}  free {r['free']}  "
              f"played {r['move']:12s}  {r['spec']}")


if __name__ == "__main__":
    main()
