"""
Tactic suite from real games: positions with an objective answer.

    python tools/tactic_suite.py build            # data/tactics/suite.json
    python tools/tactic_suite.py run --depth 2    # solve rate per category
    python tools/tactic_suite.py run --depth 3 --cat mate --show-fails

Categories (all judged by what happened, not by the human's taste):
  mate     the human's move was a checkmate (+checkmate points to the mover).
           Solved when the engine's move also mates.
  win      the human captured a piece worth >= 5 and it was not recaptured
           within the next four plies. Solved when the engine captures at
           least as much, or mates.
  save     a piece (worth >= 3) of the mover was en prise (exposed_loss >= 3)
           and the human's move left nothing worth >= 2 en prise. Solved when
           the engine's move does the same, or captures at least 5 / mates.

A fixed-depth search is a clean, deterministic yardstick: same positions, same
answers, seconds not hours. Strong humans make these moves, so a miss is a
real tactical hole (or a horizon: try --depth + 1).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import SearchPlayer  # noqa: E402
from foursight.blunders import exposed_loss  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.replay import entries, parse_move  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.path.join(HERE, "data", "tactics", "suite.json")
VALUE = {"PAWN": 1, "KNIGHT": 3, "BISHOP": 5, "ROOK": 5, "QUEEN": 9,
         "DENOTED_QUEEN": 9, "KING": 0}


def key_of(move):
    return [move.from_square, move.to_square,
            move.promotion.name if move.promotion else 0]


def prefix(all_entries, count):
    match = Match(walking_king_random=False)

    for entry in all_entries[:count]:
        who = match.turn

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R") and len(entry) > 1
        token = entry[:-1] if flagged or resigned else entry

        if flagged:
            match.flag(who)

        if not token:
            continue

        match.play(parse_move(match, token))

        if resigned and not match.over:
            match.resign(who)

    return match


def captured_value(move):
    p = move.captured_piece

    return 0 if p is None or p.zombie else VALUE[p.type.name]


def build(args):
    cases = []

    for name in sorted(os.listdir(os.path.join(HERE, "data", "games"))):
        path = os.path.join(HERE, "data", "games", name)
        text = open(path, encoding="utf-8").read()
        lines = [l for l in text.splitlines() if l[:1].isdigit()]
        ents = entries("\n".join(lines))
        match = Match(walking_king_random=False)
        history = []                    # (index, who, move, mate, value, post_ev)

        for index, entry in enumerate(ents):
            who = match.turn

            if match.over:
                break

            if entry in ("R", "S", "#"):
                if entry == "R":
                    match.resign(who)
                continue

            flagged = entry.endswith("T")
            resigned = entry.endswith("R") and len(entry) > 1
            token = entry[:-1] if flagged or resigned else entry

            if flagged:
                match.flag(who)

            if not token:
                continue

            move = parse_move(match, token)
            live = who in match.game.active_players and who not in match.walking
            pre_loss = exposed_loss(match.game, who) if live else 0
            before = len(match.events)
            ply = match.ply
            match.play(move)
            new = match.events[before:]
            mate = any(e.kind == "checkmate" and e.player is who for e in new)
            post_loss = exposed_loss(match.game, who) if live else 0

            history.append({
                "index": index, "who": who.name, "ply": ply, "live": live,
                "move": key_of(move), "cap": captured_value(move),
                "mate": mate, "pre": pre_loss, "post": post_loss,
                "to": move.to_square,
            })

            if resigned and not match.over:
                match.resign(who)

        for k, h in enumerate(history):
            if not h["live"] or h["ply"] < args.skip_plies:
                continue

            later = history[k + 1:k + 5]
            recaptured = any(o["to"] == h["to"] and o["cap"] > 0 for o in later)
            cat = None

            if h["mate"]:
                cat = "mate"
            elif h["cap"] >= 5 and not recaptured:
                cat = "win"
            elif h["pre"] >= 3 and h["post"] <= 1:
                cat = "save"

            if cat:
                cases.append({"game": name, "index": h["index"], "cat": cat,
                              "human": h["move"], "ply": h["ply"],
                              "who": h["who"], "cap": h["cap"]})

    # even sample per category across games
    out = []

    for cat in ("mate", "win", "save"):
        rows = [c for c in cases if c["cat"] == cat]
        step = max(1, len(rows) // args.per_cat)
        out += rows[::step][:args.per_cat]
        print(f"{cat}: {len(rows)} found, {len(rows[::step][:args.per_cat])} kept")

    os.makedirs(os.path.dirname(SUITE), exist_ok=True)
    json.dump(out, open(SUITE, "w"), indent=0)
    print("wrote", SUITE, len(out))


def make_bot(args):
    from foursight.placement import PlacementParams
    given = {k: getattr(args, k) for k in
             ("temperature", "material_weight", "development_weight",
              "check_penalty") if getattr(args, k, None) is not None}
    params = PlacementParams(**given) if given else None
    bot = SearchPlayer(args.depth, 1, evaluator="placement", params=params,
                       qdepth=2,
                       quick_q=True, prune=True, tiered=True,
                       beam=(getattr(args, "beam", None) or 8) or None,
                       qsee=True, savethreat=bool(getattr(args, "save", False)))
    bot.SAVE_MAX_DEPTH = 9              # the suite searches at a fixed depth

    return bot


def judge(case, match, move):
    """Is the engine's `move` a solution of `case`?"""
    who = match.turn
    cap = captured_value(move)
    live_before = who

    if case["cat"] == "win" and cap >= case["cap"]:
        return True

    if case["cat"] == "mate" and key_of(move) == case["human"]:
        return True

    before = len(match.events)
    match.play(move)
    new = match.events[before:]
    mate = any(e.kind == "checkmate" and e.player is live_before for e in new)

    if mate:
        return True

    if case["cat"] == "save":
        return cap >= 5 or exposed_loss(match.game, live_before) <= 1

    return False


def run(args):
    suite = json.load(open(SUITE))
    if args.spec:
        from foursight.botspecs import make_factory
        bot = make_factory(args.spec)(1)
    else:
        bot = make_bot(args)

    cache, results, fails, detail = {}, {}, [], []
    started = time.time()

    for case in suite:
        if args.cat and case["cat"] != args.cat:
            continue

        if case["game"] not in cache:
            text = open(os.path.join(HERE, "data", "games", case["game"]),
                        encoding="utf-8").read()
            lines = [l for l in text.splitlines() if l[:1].isdigit()]
            cache[case["game"]] = entries("\n".join(lines))

        ents = cache[case["game"]]
        match = prefix(ents, case["index"])
        entry = ents[case["index"]]

        if entry.endswith("T") and len(entry) > 1:
            match.flag(match.turn)

        moves = sorted(match.legal_moves(), key=lambda m: tuple(key_of(m)))
        bot._prepare(match)
        scores = bot._root_scores(match.game, moves, args.depth)
        best = max(scores)
        top = [m for m, s in zip(moves, scores) if s >= best - 1e-9]
        picked = top[0]
        flagged_case = entry.endswith("T") and len(entry) > 1
        # Equal best scores are a tie the engine would break arbitrarily;
        # score the fraction of tied moves that solve the case (<= 40 tried).
        tried = top[:40]
        passed = sum(bool(judge(
            case, _flagged(ents, case) if flagged_case
            else prefix(ents, case["index"]), m)) for m in tried)
        ok = passed / len(tried)
        results.setdefault(case["cat"], []).append(ok)
        detail.append({"game": case["game"], "index": case["index"],
                       "cat": case["cat"], "ok": ok,
                       "move": [picked.from_square, picked.to_square],
                       "cap": captured_value(picked),
                       "ties": len(top)})

        if not ok:
            fails.append((case, picked))

    print(f"depth {args.depth}   ({time.time() - started:.0f}s)")
    total = solved = 0

    for cat, rs in results.items():
        print(f"  {cat:5s} {sum(rs):5.1f}/{len(rs):3d}  {100 * sum(rs) / len(rs):.0f}%")
        total += len(rs)
        solved += sum(rs)

    print(f"  all   {solved:.1f}/{total}  {100 * solved / max(1, total):.0f}%")

    if args.dump:
        json.dump(detail, open(args.dump, "w"))

    if args.show_fails:
        for case, picked in fails:
            print(f"  FAIL {case['cat']:5s} {case['game']} round {case['ply'] // 4 + 1}"
                  f" {case['who']}: human {case['human'][0]}-{case['human'][1]}"
                  f"  engine {picked.from_square}-{picked.to_square}")


def _flagged(ents, case):
    match = prefix(ents, case["index"])
    match.flag(match.turn)

    return match


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("build", "run"))
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--per-cat", type=int, default=60)
    ap.add_argument("--skip-plies", type=int, default=12)
    ap.add_argument("--cat", default="")
    ap.add_argument("--show-fails", action="store_true")
    for name in ("temperature", "material_weight", "development_weight",
                 "check_penalty"):
        ap.add_argument("--" + name.replace("_", "-"), dest=name, type=float,
                        default=None,
                        help="evaluation parameter (default: engine default)")
    ap.add_argument("--beam", type=int, default=None,
                    help="moves kept per node (default 8; 999 = all)")
    ap.add_argument("--spec", default="",
                    help="solve with this bot spec's own settings, e.g. "
                         "placement:auto:qevade (its depth is still --depth)")
    ap.add_argument("--dump", default="",
                    help="write per-position results (json) for comparisons")
    ap.add_argument("--save", action="store_true",
                    help="the save rule (a piece already attacked is saved)")
    args = ap.parse_args()
    (build if args.mode == "build" else run)(args)


if __name__ == "__main__":
    main()
