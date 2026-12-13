"""How often do real games reach a position where two-player root pruning
could apply (exactly two active players, no walking king)?

    python tools/twoplayer_survey.py data/games/*.txt
    python tools/twoplayer_survey.py games_arena_29/*.pgn --bots placement

For each game: the plies played, the plies whose mover faced an eligible
position, whether the game ever reached one. With --bots PREFIX only the
moves of colours whose PGN header name starts with PREFIX are counted (the
bot under test); without it every ply counts.
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.replay import replay  # noqa: E402

COLOURS = ("Red", "Blue", "Yellow", "Green")


def eligible(match):
    g = match.game

    return (not match.over and len(g.active_players) == 2
            and not g.walking)


_BOT = []


def cuttable(match):
    """Do the two players' static utilities sum to about -3 (the places 1 and
    2)? Only then can the cutoff fire at all: when an eliminated player still
    outranks one of them on points the sum is lower and no reply refutes."""
    from foursight.botspecs import make_factory
    from foursight.search import play_and_search

    if not _BOT:
        _BOT.append(make_factory("placement:auto")(1))

    moves = match.legal_moves()

    if not moves:
        return False

    _BOT[0]._prepare(match)
    pos = play_and_search(match.game, moves[0], 0)

    return sum(v.total() for v in pos.players.values()) > -3.0 - 0.002


def survey(path, prefix):
    text = open(path, encoding="utf-8").read()
    names = dict(re.findall(r'^\[(Red|Blue|Yellow|Green) "([^"]*)"\]', text, re.M))
    body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
    state = {"plies": 0, "elig": 0, "first": None, "turn": None, "ok": False,
             "cut": 0, "is_cut": False}

    def on_entry(number, entry, match):
        # the position the mover of this entry faced is the previous state
        mover = state["turn"]

        if mover is not None and (not prefix or names.get(
                COLOURS[mover.value - 1],
                "").startswith(prefix)):
            state["plies"] += 1

            if state["ok"]:
                state["cut"] += state["is_cut"]
                state["elig"] += 1
                state["first"] = state["first"] or number

        state["ok"] = eligible(match)
        state["is_cut"] = state["ok"] and cuttable(match)
        state["turn"] = None if match.over else match.turn

    try:
        replay(body, on_entry=on_entry)
    except Exception as exc:        # a malformed or pasted-partial game
        return None, str(exc)

    return state, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--bots", default="", help="name prefix of the bot's seats")
    a = ap.parse_args()
    rows, bad = [], 0

    for p in a.paths:
        st, err = survey(p, a.bots)

        if st is None:
            bad += 1
            continue

        rows.append((p, st))

    plies = sum(s["plies"] for _, s in rows)
    elig = sum(s["elig"] for _, s in rows)
    reach = sum(1 for _, s in rows if s["elig"])
    n = len(rows)
    print(f"games {n} (unreadable {bad}); counted plies {plies}")
    print(f"games that reach an eligible position: {reach}/{n} = {reach / max(n, 1):.0%}")
    print(f"eligible share of plies: {elig}/{plies} = {elig / max(plies, 1):.1%}")

    cut = sum(s["cut"] for _, s in rows)
    creach = sum(1 for _, s in rows if s["cut"])
    print(f"... of which the totals sum to -3 (cutoff can fire): {cut}/{plies} = "
          f"{cut / max(plies, 1):.1%} of plies, in {creach}/{n} games")

    if reach:
        mean = sum(s["elig"] for _, s in rows if s["elig"]) / reach
        print(f"plies per game that reaches one: {mean:.1f}")


if __name__ == "__main__":
    main()
