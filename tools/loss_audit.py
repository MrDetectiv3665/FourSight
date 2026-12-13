"""Where do the bot's games lose places?  An audit of saved arena games.

    python tools/loss_audit.py data/arena_games/arena29/*.txt
    python tools/loss_audit.py DIR --seats "placement" --top 4 --deep 5 --out audit

For every bot seat of every game (a seat whose player name matches --seats):

 1. Trajectory. At each of the seat's own turns the position is searched at
    --shallow plies with the engine's own evaluation (expected final place of
    the mover, so a lower number is better) and the best move's value is the
    "estimated place" there. The drop at a move is the estimated place at the
    seat's NEXT turn minus the one before it (positive = worse). For the last
    move before the seat's game ended the "next" value is the place it
    actually finished in. Drops are ranked within each seat-game.
 2. Re-examination. The largest drops (--top per seat-game, at least
    --min-drop places) are searched again at --deep plies from the position
    BEFORE the move: the value of the best move against the value of the move
    played is the regret (places the better move was worth). A drop whose
    regret is under --small (default 0.05) is "position": the move was as good
    as the deeper search can find, the position declined for other reasons
    (the opponents' moves, or a horizon the shallow trajectory misjudged); over
    --large (0.15) it is "move": a better move existed; in between "unclear".
 3. Mechanism of the played move, from the position and the real continuation:
      king      the mover was checkmated / lost its king within 12 plies
      moved     the moved piece itself stands where it loses material
      exposed   the move leaves another piece losing material, that was not
      ignored   a piece already losing material before the move is still so
      tactic    material was lost within 4 plies none of the above explains
      other     none of those: positional / slower / unclear
    (exchange_loss from foursight.blunders decides "loses material", >= 1.)
    Time pressure is a separate flag, from the search tag of that move when the
    game has one: the search timed out, finished at depth 3 or less, or the
    clock was under 15 s.
 4. Report. Per mechanism: events, GAMES that have one (an event is not an
    independent observation: games are the unit), places of regret in total,
    per event and per seat-game with a bootstrap interval over seat-games,
    and how many of the top drops were "position" rather than "move".

Search values come from the native library (placement:auto without the book);
without it everything is skipped. Estimated places carry the horizon noise of
a --shallow search, which is why only the regret of the re-search is added up.
"""

import argparse
import csv
import glob
import math
import os
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight import match as M  # noqa: E402
from foursight.blunders import exchange_loss  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.ordering import _move_features, order_tiered  # noqa: E402
from foursight.pieces import Color, PieceType  # noqa: E402
from foursight.replay import replay  # noqa: E402

CATEGORIES = ["king", "moved", "exposed", "ignored", "tactic", "other"]
FLOOR = -4.0                       # a blundered move (-inf) is the worst place
_BOT = {}


def tags(text):
    return dict(re.findall(r'^\[(\w+) "([^"]*)"\]', text, re.M))


def search_tags(t):
    """{colour: {ply number: (depth, timed out, remaining clock)}}"""
    out = {}

    for color in Color:
        raw = t.get("Search" + color.name.title(), "")
        rows = {}

        for part in raw.split(";"):
            m = re.match(r"\s*(\d+):d(\d+)(.*)", part)

            if m:
                rest = m.group(3)
                r = re.search(r"\br([\d.]+)", rest)
                rows[int(m.group(1))] = (int(m.group(2)), bool(re.search(r"\bT\b", rest)),
                                         float(r.group(1)) if r else None)

        out[color] = rows

    return out


def bot():
    if "b" not in _BOT:
        _BOT["b"] = make_factory("placement:auto:nobook")(1)

    return _BOT["b"]


def values(match, depth):
    """({move_key: score}, moves) for the player to move, score = minus the
    expected place after `depth` plies (higher is better); None when the
    library cannot search the position."""
    b = bot()
    game = match.game
    b._prepare(match)
    game.root_color = game.turn
    game.root_ply = len(game.history)
    moves = sorted(match.legal_moves(), key=M.move_key)
    order_tiered(game, moves)
    b._native_sync(game)

    if b._native_q is None:
        return None

    scores = b._score_root(game, moves, depth)

    return {M.move_key(m): (FLOOR if s == float("-inf") else float(s))
            for m, s in zip(moves, scores)}


def losing(game, color):
    """{piece id: exchange loss} for the pieces of `color` that would lose
    material if taken (kings left out)."""
    out = {}

    for p in list(game.board._pieces.values()):
        if p.color is not color or p.type is PieceType.KING or p.square is None or p.zombie:
            continue

        loss = exchange_loss(game, p.square, p, color)

        if loss >= 1:
            out[p.id] = loss

    return out


def run(path, a, shallow_cache=None):
    """Audit one game file: list of per seat-game results."""
    text = open(path, encoding="utf-8").read()
    t = tags(text)
    seats = [c for c in Color if re.search(a.seats, t.get(c.name.title(), ""), re.I)]

    if not seats:
        return []

    stags = search_tags(t)
    original = M.Match.play
    log = {c: [] for c in seats}          # per seat: own turns in order
    plies = []                            # every ply: facts for the continuation
    state = {"deep": {}, "wanted": {}}    # filled in pass 2

    def play(self, move):
        who = self.turn
        before_events = len(self.events)
        row = None

        if not self.over and who in seats and who not in self.walking and a.stage == 1:
            legal = self.legal_moves()

            if len(legal) > 1:
                v = values(self, a.shallow)

                if v is not None:
                    key = M.move_key(move)
                    row = dict(ply=self.ply, color=who, best=max(v.values()),
                               played=v.get(key, FLOOR), n=len(v))
                    log[who].append(row)

        if a.stage == 2 and (who, self.ply) in state["wanted"]:
            state["deep"][(who, self.ply)] = deep_row(self, move, a)

        piece_id = move.piece.id if getattr(move, "piece", None) is not None else None
        cap = move.captured_piece
        result = original(self, move)
        plies.append(dict(ply=len(plies), color=who, piece=piece_id,
                          to=getattr(move, "to_square", None),
                          cap_color=None if cap is None else cap.color,
                          cap_zombie=bool(cap is not None and cap.zombie),
                          cap_type=None if cap is None else cap.type,
                          events=[(e.kind, e.player, e.detail) for e in self.events[before_events:]]))

        return result

    # pass 1: trajectory (skipped when the flagged moves come from --events)
    a.stage = 0 if a.events else 1
    M.Match.play = play

    try:
        final = replay(text)
    except Exception as exc:
        print(f"{os.path.basename(path)}: replay stopped ({str(exc)[:60]})", flush=True)
        final = None
    finally:
        M.Match.play = original

    if final is None:
        return []

    place, _ = M.compute_placements(final.points)
    results = []
    flagged = {}

    if a.events:
        given = a.events.get(os.path.basename(path), [])
        seats = sorted({Color[g["color"]] for g in given}, key=list(Color).index)
        log = {c: [] for c in seats}

        for g in given:
            c = Color[g["color"]]
            log[c].append(dict(ply=int(g["ply"]), color=c, before=float(g["before"]),
                               after=float(g["after"]), drop=float(g["drop"])))

    for c in seats:
        rows = log[c]

        if a.events:
            top = rows
        else:
            for k, r in enumerate(rows):
                nxt = -rows[k + 1]["best"] if k + 1 < len(rows) else float(place[c])
                r["before"] = -r["best"]
                r["after"] = nxt
                r["drop"] = nxt - r["before"]
                r["terminal"] = k + 1 >= len(rows)

            top = sorted((r for r in rows if r["drop"] >= a.min_drop),
                         key=lambda r: -r["drop"])[:a.top]

        for r in top:
            flagged[(c, r["ply"])] = r

        results.append(dict(game=os.path.basename(path), color=c, final=place[c],
                            turns=len(rows), rows=rows, top=top))

    # pass 2: the deep look at the flagged moves, and the mechanism
    state["wanted"] = flagged
    state["deep"] = {}
    a.stage = 2
    plies.clear()
    M.Match.play = play

    try:
        replay(text)
    except Exception:
        pass
    finally:
        M.Match.play = original

    for res in results:
        for r in res["top"]:
            d = state["deep"].get((res["color"], r["ply"]))

            if d is None:
                r["deep"] = None
                continue

            r.update(d)
            t0 = r["ply"]
            tag = stags.get(res["color"], {}).get(t0 + 1)
            r["pressure"] = bool(tag and (tag[1] or tag[0] <= 3 or (tag[2] is not None and tag[2] < 15)))
            r["tag"] = tag
            r["mech"] = mechanism(r, res["color"], plies, t0, a)

    return results


def better_does(game, best, played):
    """One phrase for what the better move did that the played one did not."""
    bf, pf = _move_features(game, best), _move_features(game, played)

    if bf.get("mate"):
        return "mate"

    bcap, pcap = bf["live_victim"] > 0, pf.get("live_victim", 0) > 0

    if bcap and (not pcap or bf["gain"] >= pf.get("gain", 0) + 1):
        return "bigger capture" if pcap else "capture forgone"

    if bf["checked"] and not pf.get("checked"):
        return "check"

    if bf["from_loss"] > 0 and bf["from_loss"] > pf.get("from_loss", 0):
        return "rescue attacked piece"

    if bf["castle"] or best.piece.type is PieceType.KING:
        return "king move / castle"

    if pf.get("to_loss", 0) > 0 and bf["to_loss"] == 0:
        return "safer square"

    kind = "pawn" if best.piece.type is PieceType.PAWN else "piece"

    return f"quiet {kind} move"


def deep_row(match, move, a):
    """At the position before `move`: deep values, and what the move leaves
    en prise (the position itself is restored)."""
    v = values(match, a.deep)

    if v is None:
        return None

    game = match.game
    me = match.turn
    h0 = losing(game, me)
    key = M.move_key(move)
    best = max(v.values())
    played = v.get(key, FLOOR)
    bykey = {M.move_key(m): m for m in match.legal_moves()}
    best_key = max(v, key=v.get)
    does = better_does(game, bykey[best_key], move) if best_key != key else "same move"
    game.make_move(move)

    try:
        h1 = losing(game, me)
    finally:
        game.undo_move()

    return dict(deep=True, d_best=best, d_played=played, regret=best - played,
                h0=h0, h1=h1, moved=move.piece.id if getattr(move, "piece", None) else None,
                best_move=best_key, played_move=key, does=does,
                played_kind=move.piece.type.name)


def mechanism(r, color, plies, t0, a):
    """Which of CATEGORIES describes the move (see the module docstring)."""
    after = plies[t0 + 1:t0 + 13]

    for p in after:
        for kind, player, detail in p["events"]:
            if player == color and kind in ("eliminated", "king_out"):
                return "king"

    near = plies[t0 + 1:t0 + 5]
    lost = [p for p in near if p["cap_color"] == color and not p["cap_zombie"]
            and p["cap_type"] is not PieceType.KING]
    moved, h0, h1 = r["moved"], r["h0"], r["h1"]

    if moved in h1:
        return "moved"

    if any(pid not in h0 for pid in h1):
        return "exposed"

    if any(pid in h0 for pid in h1):
        return "ignored"

    return "tactic" if lost else "other"


def interval(values, rng, n=2000):
    """95% bootstrap interval of the mean over the units in `values`."""
    if len(values) < 2:
        return (float("nan"), float("nan"))

    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))

    return means[int(0.025 * n)], means[int(0.975 * n)]


def report(results, a):
    rng = random.Random(1)
    seatgames = len(results)
    games = len({r["game"] for r in results})
    flagged = [(res, r) for res in results for r in res["top"] if r.get("deep")]
    print(f"\n{games} games, {seatgames} seat-games audited, "
          f"{sum(r['turns'] for r in results)} own turns searched at depth {a.shallow}; "
          f"{len(flagged)} flagged drops (top {a.top} per seat-game, drop >= {a.min_drop}) "
          f"re-searched at depth {a.deep}.")

    if not flagged:
        return

    kind = lambda r: ("move" if r["regret"] >= a.large else
                      "position" if r["regret"] < a.small else "unclear")
    counts = defaultdict(int)

    for _res, r in flagged:
        counts[kind(r)] += 1

    drops = sum(r["drop"] for _res, r in flagged)
    print(f"Of the flagged drops: {counts['move']} 'move' (a better move was worth >= {a.large}), "
          f"{counts['unclear']} unclear, {counts['position']} 'position' (< {a.small}: the move was "
          f"as good as the deep search finds). Mean drop {drops / len(flagged):.2f} places, "
          f"mean regret {sum(r['regret'] for _res, r in flagged) / len(flagged):.2f}.")
    print("\nMechanism of the played move (regret counted only for 'move' + 'unclear' drops):")
    print(f"{'category':10s} {'events':>6s} {'games':>5s} {'regret':>7s} {'per event':>9s} "
          f"{'per seat-game (95% CI)':>26s} {'time-pressure':>13s}")
    units = [res for res in results]

    for cat in CATEGORIES:
        ev = [(res, r) for res, r in flagged if r["mech"] == cat and kind(r) != "position"]
        per = defaultdict(float)

        for res, r in ev:
            per[(res["game"], res["color"])] += r["regret"]

        vec = [per.get((res["game"], res["color"]), 0.0) for res in units]
        lo, hi = interval(vec, rng)
        tp = sum(1 for _res, r in ev if r["pressure"])
        tot = sum(r["regret"] for _res, r in ev)
        print(f"{cat:10s} {len(ev):6d} {len({res['game'] for res, _ in ev}):5d} {tot:7.2f} "
              f"{tot / len(ev) if ev else 0:9.2f} "
              f"{sum(vec) / len(vec):9.3f} [{lo:.3f}, {hi:.3f}] {tp:9d}/{len(ev)}")

    for title, sel in (("all move/unclear drops", None), ("mechanism 'other' only", "other")):
        ev = [(res, r) for res, r in flagged if kind(r) != "position"
              and (sel is None or r["mech"] == sel)]
        print(f"\nWhat the better move did, {title} ({len(ev)} events):")
        print(f"{'better move':26s} {'events':>6s} {'games':>5s} {'regret':>7s} {'per event':>9s} "
              f"{'played piece':>22s}")
        groups = defaultdict(list)

        for res, r in ev:
            groups[r["does"]].append((res, r))

        for name, rows in sorted(groups.items(), key=lambda kv: -sum(r["regret"] for _x, r in kv[1])):
            tot = sum(r["regret"] for _x, r in rows)
            kinds = defaultdict(int)

            for _x, r in rows:
                kinds["N" if r["played_kind"] == "KNIGHT" else r["played_kind"][:1]] += 1

            mix = " ".join(f"{k}{n}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])[:4])
            print(f"{name:26s} {len(rows):6d} {len({x['game'] for x, _ in rows}):5d} {tot:7.2f} "
                  f"{tot / len(rows):9.2f} {mix:>22s}")

    allp = [(res, r) for res, r in flagged if r["pressure"]]
    print(f"\nTime pressure (search timed out, depth <= 3 or clock < 15 s): "
          f"{len(allp)} of {len(flagged)} flagged drops "
          f"({sum(1 for _res, r in allp if kind(r) != 'position')} of them 'move'/'unclear', "
          f"regret {sum(r['regret'] for _res, r in allp if kind(r) != 'position'):.2f}). "
          f"Games without search tags have none flagged.")
    total = sum(r["regret"] for _res, r in flagged if kind(r) != "position")
    print(f"Total regret of flagged 'move'/'unclear' drops: {total:.2f} places over "
          f"{seatgames} seat-games = {total / seatgames:.3f} per seat-game.")

    if a.out:
        with open(a.out + "_events.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["game", "color", "ply", "final_place", "before", "after", "drop",
                        "d_best", "d_played", "regret", "kind", "mechanism", "pressure",
                        "best_move", "played_move", "better_move_does", "played_kind"])

            for res, r in flagged:
                w.writerow([res["game"], res["color"].name, r["ply"], res["final"],
                            f"{r['before']:.3f}", f"{r['after']:.3f}", f"{r['drop']:.3f}",
                            f"{r['d_best']:.3f}", f"{r['d_played']:.3f}", f"{r['regret']:.3f}",
                            kind(r), r["mech"], int(r["pressure"]), r["best_move"],
                            r["played_move"], r["does"], r["played_kind"]])

        print("wrote", a.out + "_events.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+", help="game files or folders")
    ap.add_argument("--seats", default="placement", help="regex of the player names to audit")
    ap.add_argument("--shallow", type=int, default=3)
    ap.add_argument("--deep", type=int, default=5)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--min-drop", type=float, default=0.15)
    ap.add_argument("--small", type=float, default=0.05)
    ap.add_argument("--large", type=float, default=0.15)
    ap.add_argument("--out", default="")
    ap.add_argument("--events", default="",
                    help="an earlier *_events.csv: re-search just those moves "
                         "(skips the trajectory pass)")
    a = ap.parse_args()
    paths = []

    if a.events:
        by_game = defaultdict(list)

        for row in csv.DictReader(open(a.events, newline="")):
            by_game[row["game"]].append(row)

        a.events = dict(by_game)
        a.files = [f for f in a.files]

    for f in a.files:
        paths += sorted(glob.glob(os.path.join(f, "*"))) if os.path.isdir(f) else [f]

    results = []

    for i, p in enumerate(paths, 1):
        res = run(p, a)
        results += res
        print(f"[{i}/{len(paths)}] {os.path.basename(p)}: {len(res)} seats, "
              f"{sum(len(r['top']) for r in res)} drops flagged", flush=True)

    report(results, a)


if __name__ == "__main__":
    main()
