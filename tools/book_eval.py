"""How predictive is an opening book of strong players' moves?

    python tools/book_eval.py [--min-elo 2000] [--moves 10]

Replays the first --moves own moves of every seat in data/games and
data/games_clock (one game per id). For each own move the legal moves are
ranked by a book built from the OTHER games (leave one game out):
  flat    count of the canonical (from, to) move anywhere in the openings
          (the current foursight.book: position independent)
  own     count of the move after the same canonical sequence of this seat's
          own earlier moves, backing off to shorter histories, then to flat
Reports, per own-move number: moves, how many had any book entry, top-1 and
top-3 hit rate, among the legal moves, for the moves of players >= min-elo.
"""
import argparse
import glob
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def games(args):
    seen = {}
    for folder in ("data/games", "data/games_clock"):
        for path in sorted(glob.glob(os.path.join(folder, "game_*.*"))):
            gid = re.search(r"(\d+)", os.path.basename(path)).group(1)
            seen.setdefault(gid, path)
    return list(seen.values())


def one(job):
    path, nmoves, min_elo = job
    from foursight import match as M
    from foursight.book import canonical
    from foursight.replay import replay
    text = open(path, encoding="utf-8").read()
    tags = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', text, re.M))
    rows = []
    own = defaultdict(list)
    orig = M.Match.play

    def play(self, move):
        who = self.turn
        n = len(own[who])

        if not self.over and who not in self.walking and n < nmoves:
            elo = int(tags.get(who.name.title() + "Elo", 0) or 0)
            legal = self.legal_moves()
            rows.append(dict(game=os.path.basename(path), color=who.name, n=n + 1, elo=elo,
                             hist=tuple(own[who]),
                             legal=[canonical(who, m) for m in legal],
                             chosen=canonical(who, move)))
            own[who].append(canonical(who, move))
        return orig(self, move)

    M.Match.play = play
    try:
        replay(text)
    except Exception:
        pass
    finally:
        M.Match.play = orig
    return rows


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-elo", type=int, default=2000)
    ap.add_argument("--moves", type=int, default=10)
    ap.add_argument("--hist", type=int, default=3, help="own earlier moves in the key")
    a = ap.parse_args()
    files = games(a)
    rows = []
    with Pool(2) as p:
        for r in p.imap_unordered(one, [(f, a.moves, a.min_elo) for f in files]):
            rows.extend(r)

    strong = [r for r in rows if r["elo"] >= a.min_elo]
    print(f"{len(files)} games, {len(rows)} own moves, {len(strong)} by players >= {a.min_elo}")
    flat = Counter()
    keyed = defaultdict(Counter)
    for r in strong:
        flat[r["chosen"]] += 1

        for k in range(0, min(a.hist, len(r["hist"])) + 1):
            keyed[r["hist"][len(r["hist"]) - k:] if k else ()][r["chosen"]] += 1

    # leave one game out: subtract that game's own contribution
    bygame = defaultdict(list)
    for r in strong:
        bygame[r["game"]].append(r)

    stats = defaultdict(lambda: Counter())
    for r in rows:
        if r["elo"] < a.min_elo:
            continue
        g = bygame[r["game"]]
        sub_flat = Counter(x["chosen"] for x in g)
        sub_key = defaultdict(Counter)
        for x in g:
            for k in range(0, min(a.hist, len(x["hist"])) + 1):
                sub_key[x["hist"][len(x["hist"]) - k:] if k else ()][x["chosen"]] += 1

        def score_flat(m):
            return flat[m] - sub_flat[m]

        def score_own(m):
            for k in range(min(a.hist, len(r["hist"])), 0, -1):
                key = r["hist"][len(r["hist"]) - k:]
                tot = sum(keyed[key].values()) - sum(sub_key[key].values())

                if tot >= 3:
                    return (k, (keyed[key][m] - sub_key[key][m]) / tot)

            return (0, score_flat(m))

        n = r["n"]
        for name, fn in (("flat", score_flat), ("own", score_own)):
            ranked = sorted(r["legal"], key=lambda m: -(fn(m) if name == "flat" else fn(m)[1] + 1000 * fn(m)[0]
                                                         if False else (fn(m) if name == "flat" else fn(m)[1])))
            top = ranked[:3]
            have = (fn(r["chosen"]) > 0) if name == "flat" else (fn(r["chosen"])[0] > 0 or fn(r["chosen"])[1] > 0)
            st = stats[(name, n)]
            st["n"] += 1
            st["top1"] += ranked[0] == r["chosen"]
            st["top3"] += r["chosen"] in top
            st["seen"] += bool(have)
            st["covered"] += (name == "own" and fn(r["chosen"])[0] > 0) or (name == "flat")

    print(f"\n{'move':>4} {'n':>5} | {'flat top1':>9} {'top3':>6} | {'own top1':>9} {'top3':>6}  history-covered")
    for n in range(1, a.moves + 1):
        f, o = stats[("flat", n)], stats[("own", n)]
        if not f["n"]:
            continue
        print(f"{n:>4} {f['n']:>5} | {f['top1'] / f['n']:9.2f} {f['top3'] / f['n']:6.2f} | {o['top1'] / o['n']:9.2f} {o['top3'] / o['n']:6.2f}  {o['covered'] / o['n']:.2f}")


if __name__ == "__main__":
    main()
