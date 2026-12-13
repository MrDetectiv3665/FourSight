"""Clock use per player in a chess.com game record that carries clock
comments (the 2026-12 format: every move followed by
`{[%clk h:mm:ss.s] [%ts ms]}`, one numbered line per round, moves in
algebraic form without the from-square).

    python tools/clock_usage.py game.pgn [more.pgn ...]

%clk is the player's clock after the move (the increment already added),
%ts the milliseconds since the game started. Time used for a move = the
clock before + increment - the clock after (it matches the %ts difference
to about 0.05 s). The columns of a round are Red, Blue, Yellow, Green; a
player who flagged or resigned keeps a walking king, so the column stays
and its clock reads 0 (flag) or stops (resign): those moves are skipped.
"""

import re
import statistics
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from foursight.replay import entries, replay  # noqa: E402

COLOURS = ("Red", "Blue", "Yellow", "Green")
TOKEN = re.compile(
    r"(?P<move>[^\s{]+)\s*\{\[%clk (?P<h>\d+):(?P<m>\d+):(?P<s>[\d.]+)\]"
    r" \[%ts (?P<ts>\d+)\]\}")


def read(path):
    text = open(path, encoding="utf-8").read()
    tags = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', text, re.M))
    base, _, inc = tags.get("TimeControl", "0+0").partition("+")
    delay = inc.upper().endswith("D")        # 6+15D: a delay, not an increment
    base, inc = float(base), 0.0 if delay else float(re.sub(r"[^\d.]", "", inc) or 0)
    rows = []
    tokens = []

    for line in text.splitlines():
        if not re.match(r"^\d+\.", line):
            continue

        for col, m in enumerate(TOKEN.finditer(line)):
            clk = int(m["h"]) * 3600 + int(m["m"]) * 60 + float(m["s"])
            tokens.append((col, m["move"], clk, int(m["ts"]) / 1000))

    movers = _movers(text)
    n_entries = sum(len(entries(t[1])) for t in tokens)

    if movers is None or n_entries != len(movers):
        return tags, base, inc, tokens          # fall back to the column

    # a mated player has no move in later rounds: the column shifts, so the
    # colour comes from replaying the game
    index = 0

    for col, move, clk, ts in tokens:
        k = len(entries(move))
        who = movers[index] if k else None
        index += k
        rows.append((COLOURS.index(who) if who else col, move, clk, ts))

    return tags, base, inc, rows


def _movers(text):
    """The colour that moved at each entry of the game, or None."""
    try:
        match = replay(text)
    except Exception:
        return None

    return [who.name.title() for who in match.movers]


def usage(tags, base, inc, rows):
    """{colour: [(round, seconds used, clock after, move)]}"""
    out = {c: [] for c in COLOURS}
    last = {c: base for c in COLOURS}
    rounds = {c: 0 for c in COLOURS}

    for col, move, clk, ts in rows:
        colour = COLOURS[col]
        rounds[colour] += 1
        before = last[colour]
        last[colour] = clk

        # a flagged player's king keeps walking with an empty clock; after a
        # resignation the clock stops: neither is a thinking time
        if clk == 0 or "&K" in move or (out[colour] and clk == out[colour][-1][2]):
            continue

        out[colour].append((rounds[colour], before + inc - clk, clk, move))

    return out


def report(path):
    tags, base, inc, rows = read(path)
    used = usage(tags, base, inc, rows)
    print(f"{path}: {tags.get('Variant')} {tags.get('TimeControl')}, "
          f"result {tags.get('Result')} ({tags.get('Termination')})")

    for colour in COLOURS:
        name = tags.get(colour, "?")
        elo = tags.get(colour + "Elo", "?")
        moves = used[colour]

        if not moves:
            print(f"  {colour:6s} {name} ({elo}): no timed moves")
            continue

        secs = [u for _, u, _, _ in moves]
        third = max(len(secs) // 3, 1)
        phases = [secs[:third], secs[third:2 * third], secs[2 * third:]]
        quick = sum(1 for u in secs if u < 1.0)
        print(f"  {colour:6s} {name} ({elo}): {len(secs)} timed moves, "
              f"total {sum(secs):.0f} s, median {statistics.median(secs):.1f} s, "
              f"mean {statistics.mean(secs):.1f} s, max {max(secs):.1f} s, "
              f"under 1 s {quick}/{len(secs)}; mean by third "
              + " / ".join(f"{statistics.mean(p):.1f}" if p else "-"
                           for p in phases)
              + f"; clock after the last move {moves[-1][2]:.0f} s")


def pooled(paths):
    """All games together, per time control: how long a move takes."""
    by = {}

    for path in paths:
        try:
            tags, base, inc, rows = read(path)
            used = usage(tags, base, inc, rows)
        except Exception as exc:
            print(f"skipped {path}: {str(exc)[:80]}")
            continue

        key = f"{int(base)}+{tags.get('TimeControl', '').partition('+')[2]}"
        elos = sorted(float(tags.get(c + "Elo", 0) or 0) for c in COLOURS)

        for colour, moves in used.items():
            for _, secs, clk, _m in moves:
                by.setdefault(key, []).append((secs, clk / max(base, 1)))

    for key, vals in sorted(by.items()):
        secs = sorted(v[0] for v in vals)
        n = len(secs)
        q = lambda f: secs[min(int(n * f), n - 1)]
        print(f"{key:8s} {n:6d} moves  median {q(.5):.1f} s  mean {sum(secs)/n:.1f} s  "
              f"p10 {q(.1):.1f}  p90 {q(.9):.1f}  p99 {q(.99):.1f}  under 1 s {sum(1 for x in secs if x < 1)/n:.0%}")


def _seconds(text):
    """Our tag writes minutes ("1+7", "10", "30s"); the site's is seconds."""
    m = re.match(r"^([\d.]+)(s?)(?:\+([\d.]+))?$", text)

    if not m:
        return text

    base = float(m[1]) * (1 if m[2] else 60)
    return f"{base:g}+{float(m[3] or 0):g}"


def bots(paths):
    """The bot's own spend per searched move, from the [Search<Colour>] tags
    its games carry ("26:d2 b0.74 u0.69 r21.3; ..."): u = seconds used.
    Book moves and walking-king moves have no entry. Pooled per time control
    for the same table as the humans'."""
    by = {}
    tag = re.compile(r'^\[Search(?:Red|Blue|Yellow|Green) "([^"]*)"\]', re.M)

    for path in paths:
        text = open(path, encoding="utf-8").read()
        tc = re.search(r'^\[TimeControl "([^"]*)"\]', text, re.M)
        key = _seconds(tc.group(1)) if tc else "?"

        for body in tag.findall(text):
            for part in body.split(";"):
                m = re.search(r" u([\d.]+)", part)

                if m:
                    by.setdefault(key, []).append(float(m.group(1)))

    for key, secs in sorted(by.items()):
        secs.sort()
        n = len(secs)
        q = lambda f: secs[min(int(n * f), n - 1)]
        print(f"{key:8s} {n:6d} searched moves  median {q(.5):.1f} s  mean {sum(secs)/n:.1f} s  "
              f"p10 {q(.1):.1f}  p90 {q(.9):.1f}  p99 {q(.99):.1f}  under 1 s {sum(1 for x in secs if x < 1)/n:.0%}")


def find(args):
    """The files to read: the paths given (globs allowed), else every game
    with a clock record under data/games_clock and data/games."""
    import glob

    paths = []

    for a in args:
        paths.extend(sorted(glob.glob(a)) or [a])

    if not paths:
        seen = {}

        for pattern in ("data/games_clock/game_*.pgn", "data/games/game_*.txt"):
            for f in sorted(glob.glob(pattern)):
                gid = re.search(r"game_(\d+)", f).group(1)

                if gid not in seen and "[%clk" in open(f, encoding="utf-8").read():
                    seen[gid] = f

        paths = list(seen.values())

    return paths


if __name__ == "__main__":
    # python tools/clock_usage.py              every clock game, pooled
    # python tools/clock_usage.py --each       the same, one report per game
    # python tools/clock_usage.py FILE ...     those files (globs ok), pooled
    args = sys.argv[1:]
    if args[:1] == ["--bots"]:
        import glob
        files = []

        for a in args[1:]:
            files.extend(sorted(glob.glob(a)) or [a])

        bots(files)
        sys.exit(0)

    each = "--each" in args
    paths = find([a for a in args if a != "--each"])
    print(f"{len(paths)} games")

    if each:
        for p in paths:
            report(p)
    else:
        pooled(paths)
