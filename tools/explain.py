"""
Explain what the engine computed for one move of a recorded game.

    python tools/explain.py data/games/game_112473171.txt --ply 40
    python tools/explain.py data/unmatched/game_melee_foursight_1.txt --ply 21
    python tools/explain.py 112473171 --ply 40 --depth 3 --top 6 --nosave

--ply is the 1-based ply about to be played; the engine is asked what it
would play there for the player whose turn it is.

This is a report of facts the engine worked out, not a story about intent:
the strength of each player now, the candidate moves with their search
scores (expected final place of the mover, lower is better), what each one
captures, what it leaves attacked, and the best reply the same engine finds
for the next player. The Then a "why" table breaks the top
moves into the parts the evaluation scores (points, material, development,
check) and facts it does not look at (king surroundings, attacks created,
checks, pieces left exposed), each for the best-replies line and for a
worst-case line where every opponent takes the most it can. The sentences
at the end are built only from those numbers. It has no principal variation of its own; the "reply" is a
depth-1 search by the next player, an approximation of what the search
expects to happen next.
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tactic_suite as ts  # noqa: E402
from foursight.arena import SearchPlayer  # noqa: E402
from foursight.pgn import move_text  # noqa: E402
from foursight.placement import expected_places, strengths_of, PlacementParams  # noqa: E402
from foursight.replay import entries  # noqa: E402
from foursight.evaluation import HOME_SQUARES, PIECE_VALUES  # noqa: E402,F811
from foursight.blunders import exchange_loss  # noqa: E402
from foursight.pieces import PieceType  # noqa: E402
from foursight.rules import (  # noqa: E402
    adjacent_squares, attackers_of, is_in_check, is_square_attacked,
)


def find_game(arg):
    if os.path.exists(arg):
        return arg

    here = ts.HERE

    for pattern in (f"data/games/game_{arg}.txt", f"data/unmatched/game_{arg}.txt",
                    f"data/games/{arg}", f"data/unmatched/{arg}"):
        path = os.path.join(here, pattern)

        if os.path.exists(path):
            return path

    raise SystemExit(f"no game {arg!r}")


LETTER = {PieceType.PAWN: "P", PieceType.KNIGHT: "N", PieceType.BISHOP: "B",
          PieceType.ROOK: "R", PieceType.QUEEN: "Q", PieceType.KING: "K"}


def pname(piece):
    return f"{LETTER.get(piece.type, '?')}{piece.square}"


def facts(game, me, params):
    """Plain facts about the position from `me`'s side. Nothing here is a
    guess: counts, lists and the evaluation's own components."""
    board = game.board
    opps = [c for c in game.active_players if c is not me]
    cap = game.capture_points
    f = {"points": {c: game.points[c] for c in game.active_players}}
    live = [p for p in board._pieces.values() if not p.zombie]
    mine = [p for p in live if p.color is me]
    f["material"] = sum(PIECE_VALUES[p.type] for p in mine) / 100.0
    f["developed"] = sum(
        1 for p in mine
        if p.type in (PieceType.KNIGHT, PieceType.BISHOP)
        and p.square not in HOME_SQUARES[me])
    f["in_check"] = is_in_check(board, me)
    f["gives_check"] = [c.name for c in opps if is_in_check(board, c)]

    # king: own pieces near it, enemy pieces near it, and its flight squares
    king = board.king_of(me)
    f["cover"] = f["pressure"] = f["king_attacked"] = f["king_free"] = None

    if king is not None:
        kr, kc = board._name_to_coords(king.square)
        cover = pressure = 0

        for p in live:
            if p is king:
                continue

            r, c = board._name_to_coords(p.square)
            d = max(abs(r - kr), abs(c - kc))

            if p.color is me and d <= 2:
                cover += 1
            elif (p.color in game.active_players and d <= 3
                  and p.type not in (PieceType.PAWN, PieceType.KING)):
                pressure += 1

        adj = list(adjacent_squares(board, king.square))
        attacked = sum(1 for sq in adj
                       if any(is_square_attacked(board, sq, c) for c in opps))
        free = sum(1 for sq in adj
                   if (board.piece_at(sq) is None
                       or board.piece_at(sq).color is not me)
                   and not any(is_square_attacked(board, sq, c) for c in opps))
        f.update(cover=cover, pressure=pressure, king_attacked=attacked,
                 king_free=free, king_squares=len(adj))

    # my pieces that an opponent can take at a profit
    f["exposed"] = []

    for p in mine:
        if p.type is PieceType.KING:
            continue

        loss = exchange_loss(game, p.square, p, me)

        if loss:
            f["exposed"].append((pname(p), loss))

    # opponents' pieces I attack at a profit (what I could win next move,
    # if nobody else interferes)
    f["threats"] = []

    for p in live:
        if p.color is me or p.type is PieceType.KING \
                or p.color not in game.active_players:
            continue

        mine_att = attackers_of(board, p.square, me)

        if not mine_att:
            continue

        value = cap.get(p.type, 0)
        cheapest = min(cap.get(a.type, 0) for a in mine_att)
        guarded = [d for d in attackers_of(board, p.square, p.color)
                   if d is not p]
        gain = value if not guarded else max(0, value - cheapest)

        if gain:
            f["threats"].append((p.color.name[:3], pname(p), gain))

    return f


def fmt_list(items, fmt):
    return ", ".join(fmt(i) for i in items) if items else "-"


def make(depth, save):
    bot = SearchPlayer(depth, 1, evaluator="placement", qdepth=2,
                       quick_q=True, prune=True, tiered=True, beam=8,
                       qsee=True, savethreat=save)
    bot.SAVE_MAX_DEPTH = 9
    return bot


def label(match, move):
    return move_text(match.game.board, move, move.captured_piece)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("game")
    ap.add_argument("--ply", type=int, required=True)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--spec", default=None,
                    help="score the candidates with this bot's own settings, "
                         "e.g. placement:auto:chkext or "
                         "placement:auto:mat1.4:temp17 (its depth is still "
                         "--depth; opponents' replies use the default engine)")
    ap.add_argument("--qdepth", type=int, default=None,
                    help="override the capture-resolution depth; "
                         "'--depth 1 --qdepth 0' is the engine's instant "
                         "fallback when the clock is nearly out")
    ap.add_argument("--nosave", action="store_true",
                    help="search without the attacked-piece rule")
    args = ap.parse_args()

    text = open(find_game(args.game), encoding="utf-8").read()
    ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
    idx = args.ply - 1

    if not 0 <= idx < len(ents):
        raise SystemExit(f"ply {args.ply}: the game has {len(ents)} entries")

    m = ts.prefix(ents, idx)
    me = m.turn
    params = PlacementParams()
    bot = make(args.depth, not args.nosave)

    if args.spec:
        from foursight.botspecs import make_factory

        bot = make_factory(args.spec)(1)
        params = getattr(bot, "params", None) or PlacementParams()
    if args.qdepth is not None:
        bot.qdepth = args.qdepth

    played = ents[idx].rstrip("TR")

    print(f"Ply {args.ply}: {me.name} to move.  "
          f"(depth {args.depth}, "
          + (f"settings of {args.spec}" if args.spec else
             f"attacked-piece rule {'off' if args.nosave else 'on'}") + ")\n")

    # ---- the position as the evaluation sees it
    strengths = strengths_of(m.game, params)
    places = expected_places(strengths, params.temperature)
    print("Now (static evaluation):")

    for c in m.game.active_players:
        mark = "  <- to move" if c is me else ""
        print(f"  {c.name:7s} points {m.points[c]:3d}  strength {strengths[c]:6.2f}"
              f"  expected place {places[c]:.2f}{mark}")

    exposed_now = ts.exposed_loss(m.game, me)
    print(f"\n  Material of {me.name} attacked right now: {exposed_now}"
          f"{'  (in check)' if is_in_check(m.game.board, me) else ''}")

    # ---- candidates
    moves = sorted(m.legal_moves(), key=lambda x: tuple(ts.key_of(x)))
    bot._prepare(m)
    scores = bot._root_scores(m.game, moves, args.depth)
    order = sorted(range(len(moves)), key=lambda i: -scores[i])
    best = scores[order[0]]
    chosen = order[0]
    played_i = next((i for i, mv in enumerate(moves)
                     if label(m, mv) == played), None)

    show = order[: args.top]

    if played_i is not None and played_i not in show:
        show.append(played_i)

    print(f"\nCandidates ({len(moves)} legal moves; score = expected place "
          f"of {me.name}, lower is better):")
    print(f"  {'':2s}{'move':14s}{'exp.place':>10s}{'cost':>9s}{'takes':>7s}"
          f"{'attacked after':>16s}   worst reply (most it can take)   |  the next round, each opponent's own best move")

    facts_by = {}
    detail = {}

    for i in show:
        mv = moves[i]
        k = ts.prefix(ents, idx)
        name = label(k, mv)
        gain = ts.captured_value(mv)
        k.play(mv)
        exposed = ts.exposed_loss(k.game, me)
        f_move = facts(k.game, me, params)
        chain, reply_gain = [], 0
        worst = (0, "")
        rb = make(1, not args.nosave)

        # the next round, each opponent playing its own best depth-1 move
        for _ in range(len(k.game.active_players) - 1):
            if k.over:
                break

            who = k.turn
            rm = sorted(k.legal_moves(), key=lambda x: tuple(ts.key_of(x)))

            if not rm:
                break

            # the most damaging capture of my material this opponent has
            for cand in rm:
                cg = ts.captured_value(cand)

                if (cand.captured_piece is not None
                        and cand.captured_piece.color is me and cg > worst[0]):
                    worst = (cg, f"{who.name[:3]} {label(k, cand)} (takes {cg})")

            rb._prepare(k)
            rs = rb._root_scores(k.game, rm, 1)
            top = rm[max(range(len(rm)), key=lambda j: rs[j])]
            g = ts.captured_value(top)
            hits_me = (top.captured_piece is not None
                       and top.captured_piece.color is me and g)
            chain.append(f"{who.name[:3]} {label(k, top)}"
                         + (f" (takes {g})" if g else ""))
            reply_gain += g if hits_me else 0
            k.play(top)

        f_round = facts(k.game, me, params)
        st_r = strengths_of(k.game, params)
        pl_r = expected_places(st_r, params.temperature)
        f_round["place"] = pl_r[me] if me in pl_r else None
        reply = " > ".join(chain) if chain else "-"

        # stress line: every opponent takes the most valuable piece of
        # mine it can; otherwise it plays its own depth-1 best move
        ks = ts.prefix(ents, idx)
        ks.play(mv)

        for _ in range(len(ks.game.active_players) - 1):
            if ks.over:
                break

            rm = sorted(ks.legal_moves(), key=lambda x: tuple(ts.key_of(x)))

            if not rm:
                break

            hits = [c for c in rm if c.captured_piece is not None
                    and c.captured_piece.color is me and ts.captured_value(c)]

            if hits:
                top = max(hits, key=ts.captured_value)
            else:
                rb._prepare(ks)
                rs = rb._root_scores(ks.game, rm, 1)
                top = rm[max(range(len(rm)), key=lambda j: rs[j])]

            ks.play(top)

        f_worst = facts(ks.game, me, params)
        pl_w = expected_places(strengths_of(ks.game, params), params.temperature)
        f_worst["place"] = pl_w[me] if me in pl_w else None

        tag = ("*" if i == chosen else " ") + ("P" if i == played_i else " ")
        print(f"  {tag}{name:14s}{-scores[i]:10.2f}{best - scores[i]:9.2f}"
              f"{gain:7d}{exposed:16d}   {worst[1] or '-':30s}   |  {reply}")
        facts_by[i] = (name, gain, exposed, reply_gain, worst)
        detail[i] = (name, f_move, f_round, f_worst)

    print("\n  * = the engine's choice,  P = the move played in the game")
    print("  worst reply = largest capture of your material any opponent has in the "
          "next round, before counting recaptures (so a defended piece can still show up here;\n"
          "  'attacked after' counts only what is attacked and not defended enough).")

    # ---- why: the same candidates, broken into parts
    f0 = facts(m.game, me, params)
    f0["place"] = places[me]
    cols = [chosen]

    for extra in ([played_i] if played_i is not None else []) + order[1:3]:
        if extra not in cols and len(cols) < 3:
            cols.append(extra)

    print("\nWhy: the same moves in parts.  [eval] = part of the engine's score, "
          "[not scored] = a fact the engine does not look at.\n"
          "  'worst' = every opponent in turn takes the most it can of my material "
          "(gross, no recaptures counted), so it is a stress test, not a forecast.")
    width = 30
    head = f"  {'':46s}{'now':>{width}s}" + "".join(
        f"{('*' if i == chosen else '') + ('P' if i == played_i else '') + ' ' + detail[i][0]:>{width}s}"
        for i in cols)
    print(head)

    def row(name, now, getter):
        cells = "".join(f"{getter(detail[i][1], detail[i][2], detail[i][3]):>{width}s}" for i in cols)
        print(f"  {name:46s}{now:>{width}s}{cells}")

    lead = max((c for c in f0["points"] if c is not me), key=lambda c: f0["points"][c])
    ln = lead.name[:3]
    lp = lambda f: f["points"][lead] if lead in f["points"] else 0

    row("[eval] my points (best / worst replies)", str(f0["points"][me]),
        lambda a, b, w: f"{b['points'].get(me, '-')} / {w['points'].get(me, '-')}")
    row(f"[eval] {ln} points, the leader (best / worst)", str(f0["points"][lead]),
        lambda a, b, w: f"{lp(b)} / {lp(w)}")
    row("[eval] my material (best / worst replies)", f"{f0['material']:.0f}",
        lambda a, b, w: f"{b['material']:.0f} / {w['material']:.0f}")
    row("[eval] developed N/B (best / worst)", str(f0["developed"]),
        lambda a, b, w: f"{b['developed']} / {w['developed']}")
    row("[eval] in check (best / worst)", "yes" if f0["in_check"] else "no",
        lambda a, b, w: ("yes" if b["in_check"] else "no") + " / "
        + ("yes" if w["in_check"] else "no"))
    row("[eval] my place, static (best / worst)", f"{f0['place']:.2f}",
        lambda a, b, w: (f"{b['place']:.2f}" if b.get("place") is not None else "-")
        + " / " + (f"{w['place']:.2f}" if w.get("place") is not None else "-"))
    row("[not scored] my pieces exposed", fmt_list(f0["exposed"], lambda x: f"{x[0]}:{x[1]}"),
        lambda a, b, w: fmt_list(a["exposed"], lambda x: f"{x[0]}:{x[1]}"))
    row("[not scored] I attack at a profit", fmt_list(f0["threats"], lambda x: f"{x[0]} {x[1]}:{x[2]}"),
        lambda a, b, w: fmt_list(a["threats"], lambda x: f"{x[0]} {x[1]}:{x[2]}"))
    row("[not scored] I give check to", fmt_list(f0["gives_check"], lambda x: x[:3]),
        lambda a, b, w: fmt_list(a["gives_check"], lambda x: x[:3]))

    if f0["cover"] is not None:
        row("[not scored] king: own near / enemy near", f"{f0['cover']} / {f0['pressure']}",
            lambda a, b, w: f"{a['cover']} / {a['pressure']}" if a["cover"] is not None else "-")
        row("[not scored] king flight squares free", f"{f0['king_free']}/{f0['king_squares']}",
            lambda a, b, w: f"{a['king_free']}/{a['king_squares']}" if a["king_free"] is not None else "-")

    rank = sorted(f0["points"], key=lambda c: -f0["points"][c]).index(me) + 1
    gap = f0["points"][lead] - f0["points"][me]
    print(f"\n  Standing now: {me.name} is {rank}{'st nd rd th'.split()[min(rank, 4) - 1]} "
          f"on points, {gap} behind {lead.name} ({f0['points'][lead]}). "
          "(The four expected places add up to 10, so what one player gains "
          "another loses.)")

    # what drives the gap between the chosen move and each other shown move
    def parts(i):
        _, a, _r, b = detail[i]
        out = {
            "my points": b["points"].get(me, 0) - f0["points"][me],
            "my material": params.material_weight * (b["material"] - f0["material"]),
            "development": params.development_weight * (b["developed"] - f0["developed"]),
            "check": -params.check_penalty * ((1 if b["in_check"] else 0)
                                               - (1 if f0["in_check"] else 0)),
        }
        out[f"{ln} points (leader, counts against me)"] = -(lp(b) - f0["points"][lead])
        return out

    base = parts(chosen)

    for i in cols[1:]:
        other = parts(i)
        diffs = sorted(((k, base[k] - other[k]) for k in base),
                       key=lambda kv: -abs(kv[1]))
        diffs = [(k, v) for k, v in diffs if abs(v) >= 0.05]
        print(f"\n  {detail[chosen][0]} vs {detail[i][0]}, if each opponent then takes the most it can, "
              "in strength points (positive = in favour of "
              f"{detail[chosen][0]}):")

        if not diffs:
            print("    no difference in the scored parts (the search score differs "
                  "by deeper lines than this one-round view).")

        for k, v in diffs:
            print(f"    {k:40s}{v:+6.2f}")

        if diffs:
            k, v = diffs[0]
            who = detail[chosen][0] if v > 0 else detail[i][0]
            print(f"    Biggest part: {k} ({v:+.2f}), which favours {who}.")

        notes = []
        fa, fb = detail[chosen][1], detail[i][1]

        if len(fa["exposed"]) != len(fb["exposed"]) or \
                sum(x[1] for x in fa["exposed"]) != sum(x[1] for x in fb["exposed"]):
            notes.append("what is left exposed differs")

        if fa["pressure"] is not None and (fa["pressure"], fa["cover"]) != (fb["pressure"], fb["cover"]):
            notes.append(f"king surroundings differ (own near/enemy near: "
                         f"{fa['cover']}/{fa['pressure']} vs {fb['cover']}/{fb['pressure']})")

        if sum(x[2] for x in fa["threats"]) != sum(x[2] for x in fb["threats"]):
            notes.append(f"attacks created differ ({sum(x[2] for x in fa['threats'])} vs "
                         f"{sum(x[2] for x in fb['threats'])} of profit available next move)")

        if fa["gives_check"] != fb["gives_check"]:
            notes.append("check given differs")

        if notes:
            print("    not in the score: " + "; ".join(notes) + ".")

    # ---- sentences from those numbers only
    print("\nIn words (only from the numbers above):")
    cn, cgain, cexp, crep, cworst = facts_by[chosen]
    print(f"  - The engine would play {cn} (expected place {-best:.2f}).")

    if len(order) > 1:
        second = order[1]
        print(f"  - The next best, {label(m, moves[second])}, is "
              f"{best - scores[second]:.2f} places worse by the search "
              "(a small gap means the engine saw them as nearly equal).")

    if exposed_now:
        verdict = ("leaves nothing attacked" if cexp == 0
                   else f"still leaves {cexp} attacked")
        print(f"  - {me.name} had {exposed_now} of material attacked before the "
              f"move; {cn} {verdict}.")

    if crep:
        print(f"  - After {cn}, in the next round the opponents' own best moves "
              f"take {crep} from {me.name}.")

    if played_i is not None and played_i != chosen:
        pn, pg, pe, pr, pworst = facts_by[played_i]
        gap = best - scores[played_i]
        print(f"  - The game continued with {pn}, which the engine rates "
              f"{gap:.2f} places worse; it leaves {pe} attacked"
              + (f" and allows a reply taking {pr}." if pr else "."))

        if pworst[0]:
            print(f"    Worst reply to {pn}: {pworst[1]}.")

        if pe > cexp:
            print(f"    (More material left attacked than {cn}: {pe} vs {cexp}.)")
    elif played_i == chosen:
        print("  - This is the move that was played in the game.")


if __name__ == "__main__":
    main()
