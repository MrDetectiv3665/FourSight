"""
Tactics spotter: where does the engine disagree with strong players?

Replays games in the server notation, and at every move of the watched
players asks the engine (a fixed-depth search) what it would play. It then
reports

    agreement     how often the engine's move equals the human's (ties in
                  the engine's own scores count as agreement)
    regret        how much worse the human move scores than the engine's
                  best, by the engine's own numbers (places)
    horizon       positions where the engine, one ply deeper, switches to
                  the human move: tactics it only sees with more depth
    surprises     the largest regrets: the engine thinks the human gave up
                  a lot (it may be wrong, or a sacrifice/trap it cannot see)

    py tools/spotter.py data/games/*.txt --players Luxeix
    py tools/spotter.py data/games/game_111628816.txt --min-elo 2000 --depth 2
    py tools/spotter.py data/games/*.txt --max-moves 60 --out spotter_report.txt

--players: names to watch (comma separated); --min-elo: also every player
at or above that listed rating (only when --players is not given).
Reading a report: a "round" is the number at the start of the game line,
so the position can be replayed with foursight.replay on the lines before.
Games are files containing [GameNr] blocks with the usual headers.
"""

import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.arena import SearchPlayer  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.replay import entries, parse_move  # noqa: E402

EPS = 1e-9


def key_of(move):
    return (move.from_square, move.to_square, move.promotion)


def split_games(text):
    for block in re.split(r"(?=\[GameNr)", text):
        if block.strip():
            yield block


def headers(block):
    seats = dict(re.findall(r'\[(Red|Blue|Yellow|Green) "([^"]*)"\]', block))
    elo = {c: int(v) for c, v in
           re.findall(r'\[(Red|Blue|Yellow|Green)Elo "(\d+)"\]', block)}
    number = re.search(r'\[GameNr "([^"]*)"\]', block)

    return number.group(1) if number else "?", seats, elo


def describe(match, move):
    kind = move.piece.type.name
    letter = {"KNIGHT": "N", "BISHOP": "B", "ROOK": "R", "QUEEN": "Q",
              "KING": "K"}.get(kind, "")
    sign = "x" if move.captured_piece is not None else "-"
    promo = "=D" if move.promotion else ""

    return f"{letter}{move.from_square}{sign}{move.to_square}{promo}"


def watched(seats, elo, names, min_elo):
    out = set()

    for color, name in seats.items():
        if names and name in names:
            out.add(Color[color.upper()])
        elif not names and elo.get(color, 0) >= min_elo:
            out.add(Color[color.upper()])

    return out


def analyze_game(block, bot, deep_bot, args):
    number, seats, elo = headers(block)
    wanted = watched(seats, elo, args.players, args.min_elo)
    lines = [l for l in block.split("\n") if l[:1].isdigit()]

    if not wanted or not lines:
        return None

    match = Match(walking_king_random=False)
    rows, agree, total, regrets = [], 0, 0, []
    started = time.time()
    round_of = {}

    for number_in_game, entry in enumerate(entries("\n".join(lines)), 1):
        who = match.turn

        if match.over:
            break

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R")             # a move, then resigns
        token = entry[:-1] if flagged or resigned else entry

        if flagged:
            match.flag(who)

        if not token:
            continue

        try:
            human = parse_move(match, token)
        except ValueError:
            break

        if (who in wanted and who not in match.walking
                and match.ply >= args.skip_plies
                and total < args.max_moves):
            moves = sorted(match.legal_moves(), key=key_of)

            if len(moves) > 1:
                game = match.game
                bot._prepare(match)
                scores = bot._root_scores(game, moves, args.depth)
                best = max(scores)
                index = next((i for i, m in enumerate(moves)
                              if key_of(m) == key_of(human)), None)

                if index is not None:
                    total += 1
                    vetoed = scores[index] == float("-inf")

                    if vetoed:
                        # The blunder filter forbids the human move: score
                        # everything again without it, to see the real gap.
                        game.prune_blunders = False
                        scores = bot._root_scores(game, moves, args.depth)
                        game.prune_blunders = True
                        best = max(scores)

                    regret = best - scores[index]
                    top = moves[scores.index(best)]
                    same = regret <= EPS

                    if same:
                        agree += 1

                    regrets.append(regret)
                    row = {
                        "game": number, "who": who.name, "ply": match.ply,
                        "round": match.ply // 4 + 1,
                        "human": describe(match, human),
                        "engine": describe(match, top),
                        "regret": regret, "same": same, "vetoed": vetoed,
                        "human_capture": human.captured_piece is not None,
                    }

                    row["ply_entries"] = number_in_game - 1

                    rows.append(row)

        match.play(human)

        if resigned and not match.over:
            match.resign(who)

    return {"game": number, "seats": seats, "rows": rows, "agree": agree,
            "total": total, "regrets": regrets, "seconds": time.time() - started}


def deepen(block, rows, deep_bot, depth, limit):
    """Re-search the disagreements one ply deeper (a second replay)."""
    lines = [l for l in block.split("\n") if l[:1].isdigit()]
    all_entries = entries("\n".join(lines))
    done = 0

    for row in rows:
        if row["same"] or done >= limit:
            continue

        done += 1
        match = replay_prefix(all_entries, row["ply_entries"])
        moves = sorted(match.legal_moves(), key=key_of)
        game = match.game
        deep_bot._prepare(match)
        scores = deep_bot._root_scores(game, moves, depth + 1)
        best = max(scores)
        human = next(i for i, m in enumerate(moves)
                     if describe(match, m) == row["human"])
        top = moves[scores.index(best)]
        row["deep_engine"] = describe(match, top)
        row["deep_regret"] = best - scores[human]
        row["deep_switch"] = scores[human] >= best - EPS


def replay_prefix(all_entries, count):
    match = Match(walking_king_random=False)

    for entry in all_entries[:count]:
        who = match.turn

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R")
        token = entry[:-1] if flagged or resigned else entry

        if flagged:
            match.flag(who)

        if not token:
            continue

        match.play(parse_move(match, token))

        if resigned and not match.over:
            match.resign(who)

    return match


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--players", default="", help="comma separated names")
    ap.add_argument("--min-elo", type=int, default=2500)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--max-moves", type=int, default=80,
                    help="moves analysed per game")
    ap.add_argument("--skip-plies", type=int, default=12,
                    help="leave out the opening (see the opening book)")
    ap.add_argument("--deep-limit", type=int, default=15,
                    help="disagreements re-searched one ply deeper per game")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    args.players = set(p for p in args.players.split(",") if p)

    def make():
        return SearchPlayer(args.depth, 1, evaluator="placement", qdepth=2,
                            quick_q=True, prune=True, tiered=True, beam=8,
                            qsee=True)       # the timed bots' default

    bot, deep_bot = make(), make()
    out = []
    say = out.append
    all_rows = []

    for path in args.files:
        with open(path, encoding="utf-8") as f:
            text = f.read()

        for block in split_games(text):
            result = analyze_game(block, bot, deep_bot, args)

            if result is None:
                say(f"{path}: nobody watched in this game")
                continue

            rows = result["rows"]
            watch = ", ".join(sorted({r["who"] + "=" + result["seats"][r["who"].capitalize()]
                                      for r in rows}))
            mean = (sum(result["regrets"]) / len(result["regrets"])
                    if result["regrets"] else 0.0)
            say(f"game {result['game']} ({path}): {result['total']} moves, "
                f"engine agrees {100 * result['agree'] / max(result['total'], 1):.0f}%, "
                f"mean regret {mean:.3f} places  [{watch}]  "
                f"({result['seconds']:.0f}s)")

            deepen(block, rows, deep_bot, args.depth, args.deep_limit)
            all_rows += [dict(r, game=result["game"]) for r in rows]

    say("")
    vetoes = [r for r in all_rows if r["vetoed"]]
    say(f"FILTER VETOES: human moves the blunder filter would forbid "
        f"({len(vetoes)} of {len(all_rows)}); regret is the unfiltered one:")

    for r in sorted(vetoes, key=lambda r: r["regret"]):
        say(f"  game {r['game']} round {r['round']} {r['who']}: human "
            f"{r['human']}  engine {r['engine']}  regret {r['regret']:.3f}")

    say("")
    flagged = [r for r in all_rows if r.get("deep_switch")]
    say(f"HORIZON: the human move is the engine's choice one ply deeper "
        f"({len(flagged)}):")

    for r in sorted(flagged, key=lambda r: -r["regret"]):
        say(f"  game {r['game']} round {r['round']} {r['who']}: human "
            f"{r['human']}  engine(d{args.depth}) {r['engine']}  "
            f"regret d{args.depth} {r['regret']:.3f}")

    say("")
    surprises = sorted((r for r in all_rows if not r["same"]),
                       key=lambda r: -r.get("deep_regret", r["regret"]))[:15]
    say("SURPRISES: largest regrets (the engine thinks the human gave "
        "something up):")

    for r in surprises:
        deep = r.get("deep_regret")
        extra = f"  d{args.depth + 1} regret {deep:.3f}" if deep is not None else ""
        say(f"  game {r['game']} round {r['round']} {r['who']}: human "
            f"{r['human']}  engine {r['engine']}  regret {r['regret']:.3f}{extra}")

    text = "\n".join(out)
    print(text)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
