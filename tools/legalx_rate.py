"""How often does `legalx` change the bot's move, and is the new move better?

    python tools/legalx_rate.py [--per-game 2] [--depth 4] [--ref-depth 4]

Sampled positions of real games (data/games). Two players, the default and
`legalx`, each pick a move from a fixed-depth root search (raw scores plus the
usual overlays, no clock). Where the picks differ, a reference search WITHOUT
blunder pruning (so neither rule decides what is looked at) at --ref-depth
rates both; reported as the reference score of legalx's pick minus the
default's pick, in places (+ = legalx better).
"""
import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def one(job):
    path, per_game, base, depth, ref_depth = job
    from foursight import match as M
    from foursight.botspecs import make_factory
    from foursight.ordering import order_tiered
    from foursight.replay import replay

    text = open(path, encoding="utf-8").read()
    a = make_factory(base)(1)
    b = make_factory(base + ":legalx")(1)
    out = []
    original = M.Match.play

    def pick(player, match):
        player.choose(match, None)      # sets the game's search flags
        g = match.game
        moves = sorted(match.legal_moves(), key=M.move_key)
        order_tiered(g, moves)
        g.deadline = time.perf_counter() + 1e6
        player._deadline_epoch = time.time() + 1e9
        raw = player._score_root(g, moves, depth, False)
        adj = player._adjusted(g, moves, depth, raw)
        best = max(range(len(moves)), key=lambda i: adj[i])
        return moves, best

    def play(self, move):
        if (not self.over and self.turn not in self.walking and self.ply >= 16
                and self.ply % 30 == 10 and len(out) < per_game
                and len(self.legal_moves()) > 1):
            try:
                ma, ia = pick(a, self)
                mb, ib = pick(b, self)
                key = M.move_key
                differ = key(ma[ia]) != key(mb[ib])
                reg = None

                if differ:
                    # a fresh player that prunes nothing (no blunder filter at
                    # the root or below): neither rule decides what is looked at
                    ref = make_factory(base + ":noprune")(1)
                    ref.choose(self, None)
                    g = self.game
                    mv = sorted(self.legal_moves(), key=M.move_key)
                    order_tiered(g, mv)
                    g.deadline = time.perf_counter() + 1e6
                    ref._deadline_epoch = time.time() + 1e9
                    raw = ref._score_root(g, mv, ref_depth, False)
                    names = [key(m) for m in mv]
                    ra = raw[names.index(key(ma[ia]))]
                    rb = raw[names.index(key(mb[ib]))]
                    reg = (rb - ra, max(raw) - ra, max(raw) - rb)
                    ref.close()

                out.append((os.path.basename(path), self.ply, differ,
                            key(ma[ia]), key(mb[ib]), reg))
            except Exception as exc:
                print(os.path.basename(path), self.ply, "failed:", str(exc)[:70], flush=True)

        return original(self, move)

    M.Match.play = play

    try:
        replay(text)
    except Exception:
        pass
    finally:
        M.Match.play = original

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--spec", default="placement:auto:nobook:mt1")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--ref-depth", type=int, default=5)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.games, "game_*.*")))
    files = [f for f in files if "114294384" not in f]

    if a.limit:
        files = files[:a.limit]

    rows = []

    with Pool(a.processes) as pool:
        jobs = [(f, a.per_game, a.spec, a.depth, a.ref_depth) for f in files]

        for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
            rows.extend(r)

            if i % 10 == 0:
                print(f"[{i}/{len(files)}] {len(rows)} positions, "
                      f"{sum(x[2] for x in rows)} differ", flush=True)

    n = len(rows)
    d = [x for x in rows if x[2]]
    print(f"\n{n} positions at depth {a.depth}; legalx picks a different move in "
          f"{len(d)} ({100.0 * len(d) / max(n, 1):.1f}%)")
    reg = [x[5] for x in d if x[5] is not None]

    for x in d:
        print("  differs:", x)

    if reg:
        diff = [r[0] for r in reg]
        mean = sum(diff) / len(diff)
        sd = (sum((v - mean) ** 2 for v in diff) / max(len(diff) - 1, 1)) ** 0.5
        print(f"\nreference (no pruning, depth {a.ref_depth}): legalx's pick minus the "
              f"default's {mean:+.3f} +/- {sd / len(diff) ** 0.5:.3f} over {len(diff)}; "
              f"better {sum(v > 1e-9 for v in diff)}, worse {sum(v < -1e-9 for v in diff)}, "
              f"equal {sum(abs(v) <= 1e-9 for v in diff)}")
        print(f"  regret: default {sum(r[1] for r in reg) / len(reg):.3f}, "
              f"legalx {sum(r[2] for r in reg) / len(reg):.3f}")


if __name__ == "__main__":
    main()
