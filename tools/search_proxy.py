"""
Search-quality proxy: how much worse than a deep search is the move a timed
variant plays?  (Items for clock use, quiescence, beam, evaluation weights.)

  1. build     sample positions from saved games (PGN folder) and score every
               root move with a deep reference search (native, depth REF):
                   py tools/search_proxy.py build DIR proxy.json --positions 70 --ref-depth 6 --processes 2
  2. run       each position is searched by a spec with a fixed time per move
               (`mtX` in the spec, or --mt) and the move it plays is rated
               with the reference scores:
                   py tools/search_proxy.py run proxy.json placement:auto --mt 2 --processes 2
                   py tools/search_proxy.py run proxy.json placement:auto:recheck --mt 2

Regret = reference score of the best move - reference score of the move
played (placement utility: 0.1 = a tenth of a place; a move the reference
rules out as a blunder counts BLUNDER). `agree` = the played move is a best
move of the reference. Paired comparison of two runs: `compare A.json B.json`.
"""

import argparse
import glob
import json
import math
import multiprocessing
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BLUNDER = 1.0


def position(path, idx):
    from foursight.match import Match
    from foursight.replay import entries, parse_move

    text = open(path, encoding="utf-8").read()
    ents = entries("\n".join(
        l for l in text.splitlines() if l[:1].isdigit()))
    match = Match(walking_king_random=False)

    for i, e in enumerate(ents, 1):
        if i == idx or match.over:
            break

        if e in ("R", "S", "#"):
            continue

        tok = e[:-1] if e.endswith("T") or (
            e.endswith("R") and len(e) > 1) else e

        if not tok:
            continue

        match.play(parse_move(match, tok))

    return match


def key(move):
    return f"{move.from_square}-{move.to_square}-{move.promotion or ''}"


def reference(job):
    path, idx, depths = job
    from foursight.botspecs import make_factory
    from foursight.match import move_key
    from foursight.ordering import order_tiered

    match = position(path, idx)
    game = match.game

    if match.over or match.turn not in game.active_players \
            or match.turn in match.walking:
        return None

    bot = make_factory("placement:auto:nobook")(1)
    bot._prepare(match)
    game.root_color = game.turn
    game.root_ply = len(game.history)
    moves = sorted(match.legal_moves(), key=move_key)

    if len(moves) < 2:
        return None

    order_tiered(game, moves)
    bot._native_sync(game)

    if bot._native_q is None:
        return None

    out = {"file": os.path.basename(path), "idx": idx, "moves": len(moves),
           "scores": {}}
    began = time.time()

    for d in depths:
        scores = bot._root_scores(game, moves, d)
        out["scores"][str(d)] = {key(m): (None if s == float("-inf") else s)
                                 for m, s in zip(moves, scores)}

    out["seconds"] = round(time.time() - began, 1)

    return out


def build(args):
    files = sorted(glob.glob(os.path.join(args.folder, "*.pgn")))
    rng = random.Random(args.seed)
    jobs = []
    depths = list(range(max(3, args.ref_depth - 2), args.ref_depth + 1))

    while len(jobs) < args.positions * 2:
        path = rng.choice(files)
        jobs.append((path, rng.randint(args.min_ply, args.max_ply), depths))

    from foursight.version import describe

    done = []

    # resumable: the same seed gives the same jobs, so rows already in the
    # output file are kept and skipped (a long build can be interrupted)
    if os.path.exists(args.out):
        old = json.load(open(args.out))
        done = old.get("positions", [])
        have = {(r["file"], r["idx"]) for r in done}
        jobs = [j for j in jobs if (os.path.basename(j[0]), j[1]) not in have]
        print(f"resuming with {len(done)} positions", flush=True)

    def save():
        json.dump({"folder": os.path.abspath(args.folder), "ref_depth":
                   args.ref_depth, "seed": args.seed, "build": describe(),
                   "positions": done}, open(args.out + ".tmp", "w"))
        os.replace(args.out + ".tmp", args.out)

    with multiprocessing.get_context("spawn").Pool(args.processes) as pool:
        for row in pool.imap_unordered(reference, jobs):
            if row:
                done.append(row)
                save()
                print(f"{len(done)}/{args.positions}  {row['file']} "
                      f"@{row['idx']}  {row['moves']} moves  "
                      f"{row['seconds']} s", flush=True)

                if len(done) >= args.positions:
                    pool.terminate()
                    break

    save()


def play(job):
    folder, row, spec, mt = job
    from foursight.botspecs import make_factory

    match = position(os.path.join(folder, row["file"]), row["idx"])
    bot = make_factory(spec)(1)
    began = time.time()
    decision = bot.choose(match, None)
    took = time.time() - began
    move = getattr(decision, "action", decision)

    if isinstance(move, str):          # claim_win / resign: not a move
        return None
    ref = row["scores"][str(max(int(d) for d in row["scores"]))]
    good = [v for v in ref.values() if v is not None]
    best = max(good)
    chosen = ref.get(key(move), None)
    regret = BLUNDER if chosen is None else best - chosen
    info = bot.last_search

    return {"file": row["file"], "idx": row["idx"], "regret": regret,
            "agree": chosen is not None and chosen >= best - 1e-9,
            "depth": info.get("depth"), "stop": info.get("stop"),
            "seconds": round(took, 2), "budget": info.get("budget"),
            "nodes": bot.native_nodes or info.get("nodes"),
            "native_calls": bot.native_calls, "python_calls": bot.python_calls}


def run(args):
    data = json.load(open(args.proxy))
    spec = args.spec

    if args.mt and "mt" not in spec.split(":"):
        spec += f":mt{args.mt}"

    jobs = [(data["folder"], row, spec, args.mt)
            for row in data["positions"]]

    with multiprocessing.get_context("spawn").Pool(args.processes) as pool:
        rows = [r for r in pool.map(play, jobs, chunksize=1) if r]

    from foursight.version import describe

    json.dump({"spec": spec, "build": describe(), "proxy": os.path.basename(args.proxy),
               "rows": rows}, open(args.out or
              f"proxy_run_{spec.replace(':', '_')}.json", "w"))
    summarise(spec, rows)


def summarise(name, rows):
    n = len(rows)
    reg = [r["regret"] for r in rows]
    mean = sum(reg) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in reg) / (n - 1))
    stops = {}

    for r in rows:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1

    print(f"{name}: {n} positions, mean regret {mean:.4f} +/- "
          f"{sd / math.sqrt(n):.4f}, agree {sum(r['agree'] for r in rows) / n:.1%}, "
          f"depth {sum(r['depth'] or 0 for r in rows) / n:.2f}, "
          f"used {sum(r['seconds'] for r in rows) / n:.2f} s, "
          f"nodes {sum(r.get('nodes') or 0 for r in rows) / n / 1000:.0f}k, "
          f"python searches {sum(r.get('python_calls', 0) for r in rows)} "
          f"(native {sum(r.get('native_calls', 0) for r in rows)}), stops {stops}")


def compare(args):
    a = json.load(open(args.a))
    b = json.load(open(args.b))
    ka = {(r["file"], r["idx"]): r for r in a["rows"]}
    diffs = [rb["regret"] - ka[(rb["file"], rb["idx"])]["regret"]
             for rb in b["rows"] if (rb["file"], rb["idx"]) in ka]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    print(f"{b['spec']} minus {a['spec']}: regret {mean:+.4f} +/- "
          f"{sd / math.sqrt(n):.4f} (n={n}; negative = B plays better)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("folder")
    b.add_argument("out")
    b.add_argument("--positions", type=int, default=70)
    b.add_argument("--ref-depth", type=int, default=6)
    b.add_argument("--min-ply", type=int, default=40)
    b.add_argument("--max-ply", type=int, default=260)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--processes", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("proxy")
    r.add_argument("spec")
    r.add_argument("--mt", type=float, default=0)
    r.add_argument("--out", default=None)
    r.add_argument("--processes", type=int, default=2)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    {"build": build, "run": run, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
