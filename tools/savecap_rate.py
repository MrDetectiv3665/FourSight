"""How often would `savecap` pick a different move than the default?

    python tools/savecap_rate.py [--games data/games] [--per-game 3] [--spec placement:auto:nobook:mt1]

At sampled positions of real games the bot searches once (default overlay);
at every root search the raw scores are put through the savethreat overlay
twice, without and with `savecap`, and the two best moves are compared (the
other overlays, fork/cash/mate1, are off in the default spec, book is off).
Reports the share of positions where the picks differ, and the depth at which
the final search stopped.
"""
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def one(job):
    path, per_game, spec, rdepth = job
    from foursight import match as M
    from foursight.botspecs import make_factory
    from foursight.replay import replay

    text = open(path, encoding="utf-8").read()
    player = make_factory(spec)(1)
    seen = {}
    original_adj = player._adjusted

    def adjusted(game, moves, depth, scores):
        if player.savethreat and len(moves) > 1:
            a = player._save_threatened(game, moves, scores)
            player.save_cap = True

            try:
                b = player._save_threatened(game, moves, scores)
            finally:
                player.save_cap = False

            pa = max(range(len(moves)), key=lambda i: a[i])
            pb = max(range(len(moves)), key=lambda i: b[i])
            seen["last"] = (len(moves), depth, pa != pb, a[pa] - sorted(a)[-2] if len(a) > 1 else 0.0,
                            moves[pa], moves[pb], game.turn.name)
            seen["moves"] = (list(moves), pa, pb)

        return original_adj(game, moves, depth, scores)

    player._adjusted = adjusted
    out = []
    original = M.Match.play

    def play(self, move):
        if (not self.over and self.turn not in self.walking and self.ply >= 16
                and self.ply % 24 == 8 and len(out) < per_game
                and len(self.legal_moves()) > 1):
            seen.pop("last", None)
            seen.pop("moves", None)

            try:
                player.choose(self, None)
            except Exception as exc:
                print(os.path.basename(path), self.ply, "choose failed:", str(exc)[:60], flush=True)
            else:
                if "last" in seen:
                    reg = None

                    if rdepth and seen["last"][2]:
                        # depth-`rdepth` raw scores (no overlays) of the two picks
                        import time as _t
                        mv, pa, pb = seen["moves"]
                        g = self.game
                        g.deadline = _t.perf_counter() + 1e6
                        player._deadline_epoch = _t.time() + 1e9
                        raw = player._score_root(g, mv, rdepth, False)
                        reg = (raw[pb] - raw[pa], max(raw) - raw[pa], max(raw) - raw[pb])

                    out.append((os.path.basename(path), self.ply) + seen["last"][:4]
                               + ((player.last_search or {}).get("depth", -1), reg))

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
    ap.add_argument("--per-game", type=int, default=3)
    ap.add_argument("--spec", default="placement:auto:nobook:mt1")
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--regret-depth", type=int, default=0,
                    help="for positions where the picks differ, search this deep (raw scores) and report "
                         "how much better savecap's pick is than the default's")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.games, "game_*.*")))
    files = [f for f in files if "114294384" not in f]

    if a.limit:
        files = files[:a.limit]

    rows = []

    with Pool(a.processes) as pool:
        for i, r in enumerate(pool.imap_unordered(one, [(f, a.per_game, a.spec, a.regret_depth) for f in files]), 1):
            rows.extend(r)

            if i % 10 == 0:
                print(f"[{i}/{len(files)}] {len(rows)} positions, {sum(x[4] for x in rows)} differ", flush=True)

    n = len(rows)
    d = sum(1 for x in rows if x[4])
    print(f"\n{n} positions; the savecap pick differs from the default in {d} ({100.0 * d / max(n, 1):.1f}%)")
    by = {}

    for x in rows:
        k = min(x[6], 6)
        by.setdefault(k, [0, 0])
        by[k][0] += 1
        by[k][1] += int(x[4])

    for k in sorted(by):
        print(f"  final depth {k}{'+' if k == 6 else ' '}: {by[k][0]:4d} positions, {by[k][1]} differ")

    for x in rows:
        if x[4]:
            print("  differs:", x)

    reg = [x[7] for x in rows if x[4] and x[7] is not None]

    if reg:
        import statistics as st
        diff = [r[0] for r in reg]
        mean = sum(diff) / len(diff)
        sd = st.pstdev(diff) * (len(diff) / max(len(diff) - 1, 1)) ** 0.5
        print(f"\nat depth {a.regret_depth}, savecap's pick minus the default's pick (raw places, + = savecap better): "
              f"mean {mean:+.3f} +/- {sd / len(diff) ** 0.5:.3f} over {len(diff)} positions; "
              f"better {sum(d > 1e-9 for d in diff)}, worse {sum(d < -1e-9 for d in diff)}, equal {sum(abs(d) <= 1e-9 for d in diff)}")
        print(f"  regret against the depth-{a.regret_depth} best: default {sum(r[1] for r in reg) / len(reg):.3f}, savecap {sum(r[2] for r in reg) / len(reg):.3f}")


if __name__ == "__main__":
    main()
