"""A suite of real blunders: positions where the bot lost places in one move.

    # 1. audit games (loss_audit writes PREFIX_events.csv), then collect the big ones
    python tools/loss_audit.py games/ --seats placement --out audit
    python tools/blunder_suite.py build audit_events.csv --games games/ --out suite.json

    # 2. ask any spec what it plays in each position
    python tools/blunder_suite.py run suite.json "placement:auto:nobook:mt1"
    python tools/blunder_suite.py run suite.json "placement:auto:nobook:mt1:legalx" --judge-depth 5

Each case is a position (the game text is stored in the suite, so it travels
with the file), the move the bot played, the move a deeper search liked best and
the regret between them. `run` replays to the position, lets the spec choose and
reports

  avoided   the spec does not play the move that lost places
  found     it plays the move the deeper search liked best
  regret    (with --judge-depth) the chosen move's value against the best move's
            at that depth, by a FRESH search of the position (no shared table)

A suite is a regression test for a change, not a test of strength: it contains
positions chosen BECAUSE the old build lost places there, so even a null change
"avoids" a share of them by luck of the search (time and move-order noise).
Run the unchanged spec twice to see that baseline before reading a difference.
"""
import argparse
import ast
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from foursight import match as M  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.replay import replay  # noqa: E402


class _Stop(Exception):
    pass


def position(text, ply):
    """The Match after `ply` plies of the game text."""
    match = M.Match(walking_king_random=False)

    def on_entry(number, entry, m):
        if len(m.game.history) >= ply:
            raise _Stop

    try:
        replay(text, match, on_entry)
    except _Stop:
        pass

    return match


def key_of(text):
    value = ast.literal_eval(text) if isinstance(text, str) else text

    return tuple(tuple(v) if isinstance(v, list) else v for v in value)


def find_game(name, folders):
    for folder in folders:
        for root, _dirs, files in os.walk(folder):
            if name in files:
                return os.path.join(root, name)

    return None


def build(args):
    cases = []

    for path in args.events:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))

        for r in rows:
            if r["kind"] == "position" or float(r["regret"]) < args.min_regret:
                continue

            found = find_game(r["game"], args.games)

            if found is None:
                print("game file not found:", r["game"])
                continue

            cases.append({"game": r["game"], "text": open(found, encoding="utf-8").read(),
                          "color": r["color"], "ply": int(r["ply"]),
                          "played": r["played_move"], "best": r["best_move"],
                          "regret": float(r["regret"]), "mechanism": r["mechanism"],
                          "does": r["better_move_does"]})

    cases.sort(key=lambda c: -c["regret"])
    json.dump(cases, open(args.out, "w"))
    print(f"{len(cases)} cases (regret >= {args.min_regret}) -> {args.out}; "
          f"total regret {sum(c['regret'] for c in cases):.2f} places")

    for c in cases[:10]:
        print(f"  {c['game']}@{c['ply']} {c['color']}: regret {c['regret']:.2f} "
              f"{c['mechanism']} / {c['does']}")


def judge(match, move_key, depth):
    """(value of the move, best value) by a fresh search at `depth`."""
    import loss_audit

    loss_audit._BOT.clear()
    v = loss_audit.values(match, depth)

    if v is None:
        return None

    return v.get(move_key, loss_audit.FLOOR), max(v.values())


def run(args):
    cases = json.load(open(args.suite))

    if args.limit:
        cases = cases[:args.limit]

    avoided = found = n = 0
    regrets = []
    print(f"{len(cases)} cases, spec {args.spec}")

    for c in cases:
        match = position(c["text"], c["ply"])

        if match.turn is not Color[c["color"]] or len(match.game.history) != c["ply"]:
            print(f"  {c['game']}@{c['ply']}: position mismatch, skipped")
            continue

        player = make_factory(args.spec)(args.seed)
        decision = player.choose(match, None)
        move = decision.action

        if not hasattr(move, "from_square"):
            print(f"  {c['game']}@{c['ply']}: the spec did not choose a move ({move})")
            continue

        key = M.move_key(move)
        n += 1
        ok_avoid = key != key_of(c["played"])
        ok_found = key == key_of(c["best"])
        avoided += ok_avoid
        found += ok_found
        extra = ""

        if args.judge_depth:
            fresh = position(c["text"], c["ply"])
            j = judge(fresh, key, args.judge_depth)

            if j is not None:
                regrets.append(j[1] - j[0])
                extra = f" regret {j[1] - j[0]:.2f}"

        print(f"  {c['game']}@{c['ply']} {c['color']:6s} old regret {c['regret']:.2f}: "
              f"{'avoided' if ok_avoid else 'REPEATED'}{', found best' if ok_found else ''}{extra}")

    print(f"\navoided {avoided}/{n}, found the deeper search's best move {found}/{n}"
          + (f", mean regret at depth {args.judge_depth}: {sum(regrets) / len(regrets):.3f}"
             if regrets else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("events", nargs="+", help="loss_audit *_events.csv files")
    b.add_argument("--games", nargs="+", required=True, help="folders holding the game files")
    b.add_argument("--min-regret", type=float, default=0.3)
    b.add_argument("--out", default="suite.json")
    r = sub.add_parser("run")
    r.add_argument("suite")
    r.add_argument("spec")
    r.add_argument("--judge-depth", type=int, default=0)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
