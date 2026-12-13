"""Semi-automatic search for better evaluation / search parameters.

    python tools/evolve.py run  RUNDIR [--pop 8 --keep 3 --generations 10 ...]
    python tools/evolve.py report RUNDIR
    (create the file RUNDIR/STOP to stop cleanly; `run` again resumes)

How it works (read the caveats first)
  * Candidates are parameter sets (PARAMS below) written as spec tokens on a
    base spec, e.g. placement:auto:nobook:mt0.5:mat1.2:temp12. The baseline
    (all defaults) is always in the pool as a CONTROL: its score is the noise
    of the harness, and any candidate is read against it.
  * Fitness is the lone-seat test of tools/lone_ab.py: a candidate holds ONE
    seat against three baseline bots, from balanced book positions (the modern
    setup, books/book-ffa20k-modern.txt). Score = its final place minus the
    place of the baseline in the same seat of a reference game on the same
    position (lower = better). No candidate ever plays another, so the
    population cannot team up or drift into mutual habits, and the reference
    game is shared by all candidates of a start (a start costs 1 + pool games).
  * Racing: each generation plays rounds of --round-starts new positions;
    after round 2 a candidate that is clearly worse than the best (difference
    over 2 combined standard errors) stops playing. The rest keep going to
    --rounds. Elite candidates are carried into the next generation and play
    NEW positions again, so their luck regresses; the hall of fame pools every
    game a parameter set has ever played.
  * Selection ranks by mean + 1 standard error (few games = pessimistic). The
    --keep best become parents; children are crossover + Gaussian mutation
    (relative, in log space for scale parameters), shrinking with generation.
  * Every game is saved in RUNDIR/state.json as it finishes, so a stop, a
    crash or a power cut loses at most the games in flight.

Caveats
  * Noise: one game has a standard deviation of about 1 place, so 24 games
    resolve about +/-0.2. A winner of a generation is mostly selected for luck
    unless it keeps winning on fresh positions; trust only the hall of fame
    after many games, and confirm the top candidate with a large lone_ab run
    on the held-out positions (the report prints the command).
  * Short games are not the real game: tools like savecap looked 10x better
    at 100 plies / 0.3 s than at 400 plies / 1 s. Use the longest game and
    time per move you can afford.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOK = os.path.join(HERE, "books", "book-ffa20k-modern.txt")

# name: (default, low, high, kind)   kind: log (multiplicative), lin, int
PARAMS = {
    "mat": (1.0, 0.4, 2.0, "log"),      # points of strength per point of material
    "temp": (14.0, 6.0, 30.0, "log"),   # points that make a 73% favourite
    "sw": (0.075, 0.02, 0.25, "log"),   # places off per point of material left exposed
    "dev": (0.3, 0.0, 1.2, "lin"),      # strength per developed piece
    "cp": (1.0, 0.3, 2.5, "log"),       # strength lost while in check
    "kc": (0.0, 0.0, 0.6, "lin"),       # king cover (untuned, default off)
    "kp": (0.0, 0.0, 0.6, "lin"),       # king pressure (untuned, default off)
    "hang": (0.0, 0.0, 1.0, "lin"),     # hanging pieces (untuned, default off)
    "beam": (8, 5, 10, "int"),
}
TOKENS_OFF_WHEN_DEFAULT = True


def defaults():
    return {k: v[0] for k, v in PARAMS.items()}


def clip(name, value):
    _d, lo, hi, kind = PARAMS[name]
    value = min(max(value, lo), hi)
    return int(round(value)) if kind == "int" else round(value, 3)


def token_text(name, value):
    return f"{name}{value:g}"


def spec_of(base, movetime, params):
    parts = [base, f"mt{movetime:g}"]

    for name, (dflt, _lo, _hi, _kind) in PARAMS.items():
        value = params.get(name, dflt)

        if value != dflt:
            parts.append(token_text(name, value))

    return ":".join(parts)


def key_of(params):
    return json.dumps({k: params.get(k, v[0]) for k, v in PARAMS.items()},
                      sort_keys=True)


def mutate(params, rng, sigma):
    """A child: each parameter changes with probability 0.5 (at least one
    does), by a relative step in log space or a step of sigma times the range."""
    child = dict(params)
    names = list(PARAMS)
    chosen = [n for n in names if rng.random() < 0.5] or [rng.choice(names)]

    for name in chosen:
        dflt, lo, hi, kind = PARAMS[name]
        value = child.get(name, dflt)

        if kind == "log":
            value = value * math.exp(rng.gauss(0, sigma))
        elif kind == "int":
            value = value + rng.choice((-1, 1)) * (1 + (rng.random() < sigma))
        else:
            value = value + rng.gauss(0, sigma * (hi - lo))

        child[name] = clip(name, value)

    return child


def crossover(a, b, rng):
    return {n: (a if rng.random() < 0.5 else b).get(n, PARAMS[n][0])
            for n in PARAMS}


def stats(diffs):
    """(n, mean, standard error) of a list of place differences."""
    n = len(diffs)

    if n == 0:
        return 0, 0.0, 9.9

    mean = sum(diffs) / n

    if n < 2:
        return n, mean, 9.9

    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    return n, mean, max(sd / math.sqrt(n), 1e-9)


def score(diffs):
    """Rank value, lower is better: mean + 1 standard error."""
    n, mean, se = stats(diffs)
    return mean + se if n else 99.0


# ---------------------------------------------------------------- state

def load(rundir):
    path = os.path.join(rundir, "state.json")

    if not os.path.exists(path):
        return None

    for attempt in range(40):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except PermissionError:
            time.sleep(0.25)      # someone (OneDrive, a virus scanner, report) has it open

    raise PermissionError(f"cannot read {path}")


def save(rundir, state):
    """Write state.json without ever losing a run to a file lock: Windows
    refuses to replace a file another program has open (OneDrive syncing the
    folder, a virus scanner, `report` reading it), so retry for ten seconds,
    then write straight over it, and only warn if even that fails (the next
    game saves again)."""
    path = os.path.join(rundir, "state.json")
    tmp = path + ".tmp"

    for attempt in range(40):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f)

            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25)

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f)
    except OSError as exc:
        print(f"warning: could not save state.json ({exc}); will try again "
              "after the next game. Keep runs out of a OneDrive folder.",
              flush=True)


def new_state(args):
    return {
        "config": {k: getattr(args, k) for k in (
            "base", "movetime", "max_plies", "pop", "keep", "generations",
            "rounds", "round_starts", "holdout", "seed", "sigma")},
        "gen": 0,
        "population": [defaults()],              # filled by start_generation
        "gen_state": None,
        "hall": {},                              # key -> {params, games: [[gen, start, seat, diff]]}
        "log": [],
    }


def stopped(rundir):
    return os.path.exists(os.path.join(rundir, "STOP"))


def hall_entry(state, params):
    return state["hall"].setdefault(
        key_of(params), {"params": {k: params.get(k, v[0]) for k, v in PARAMS.items()},
                         "games": []})


def start_generation(state, book_size, rng):
    cfg = state["config"]
    gen = state["gen"]
    pop = state["population"]
    base = defaults()
    pop = [base] + [p for p in pop if key_of(p) != key_of(base)]
    pending = state.pop("pending", None)

    if pending:                      # focus settings requested on the command line, applied at a generation boundary
        cfg["focus"] = pending["focus"]
        cfg["rounds"] = 1
        cfg["round_starts"] = pending["focus_starts"]

    sigma = cfg["sigma"] * (0.9 ** gen)
    parents = [p for p in pop[1:]] or [base]

    if cfg.get("focus"):
        # focus mode: no new candidates; the best sets so far (by the hall of fame) play again on new positions
        best = [r[4] for r in hall_rows(state) if key_of(r[4]) != key_of(base)][:cfg["focus"]]

        for p in pop[1:]:
            if len(best) < cfg["focus"] and key_of(p) not in {key_of(b) for b in best}:
                best.append(p)

        pop = [base] + best
        state["population"] = pop
        state["gen_state"] = {"gen": gen, "round": 0, "starts": [], "alive": list(range(len(pop))),
                              "ref": {}, "done": {}}
        return state

    attempts = 0

    while len(pop) < cfg["pop"] and attempts < 1000:
        attempts += 1

        if len(parents) > 1 and rng.random() < 0.5:
            a, b = rng.sample(parents, 2)
            child = mutate(crossover(a, b, rng), rng, sigma)
        else:
            child = mutate(rng.choice(parents), rng, sigma)

        if key_of(child) not in {key_of(p) for p in pop}:
            pop.append(child)

    state["population"] = pop[:cfg["pop"]]
    state["gen_state"] = {"gen": gen, "round": 0, "starts": [], "alive": list(range(len(state["population"]))),
                          "ref": {}, "done": {}}
    return state


def pick_starts(state, book_size, rng, count):
    cfg = state["config"]
    used = {s for h in state["hall"].values() for g in h["games"] for s in [g[1]]}
    used |= set(state["gen_state"]["starts"])
    lo = cfg["holdout"]
    free = [i for i in range(lo, book_size) if i not in used] or list(range(lo, book_size))
    return rng.sample(free, count)


def jobs_for_round(state, book, spec_field, spec_of_candidate):
    """The games of the current round that are not done yet."""
    gs = state["gen_state"]
    cfg = state["config"]
    out = []

    rs = cfg["round_starts"]

    for start in gs["starts"][gs["round"] * rs:(gs["round"] + 1) * rs]:
        fen = book[start][1]

        if str(start) not in gs["ref"]:
            out.append((spec_field, spec_field, None, start, fen,
                        "none", cfg["max_plies"], start, ("ref", start)))

        for ci in gs["alive"]:
            if f"{ci}:{start}" not in gs["done"]:
                seat = (start + ci) % 4
                out.append((spec_field, spec_of_candidate(ci), seat, start, fen,
                            "none", cfg["max_plies"], start, ("cand", ci, start, seat)))

    return out


def play_job(job):
    import lone_ab

    return job[-1], lone_ab.play_one(job[:-1])


def finish_round_stats(state):
    """Per candidate of this generation: diffs against the reference."""
    gs = state["gen_state"]
    res = {}

    for ci in range(len(state["population"])):
        res[ci] = [d for k, d in gs["done"].items() if int(k.split(":")[0]) == ci]

    return res


def record(state, tag, result):
    gs = state["gen_state"]
    _index, _lone, place, _plies = result

    if tag[0] == "ref":
        gs["ref"][str(tag[1])] = [place[k] for k in range(4)]
        return

    _, ci, start, seat = tag
    ref = gs["ref"].get(str(start))

    if ref is None:
        return

    diff = place[seat] - ref[seat]
    gs["done"][f"{ci}:{start}"] = diff
    entry = hall_entry(state, state["population"][ci])
    entry["games"].append([gs["gen"], start, seat, diff])


def eliminate(state, rnd):
    """After round 2: drop candidates clearly worse than the best."""
    gs = state["gen_state"]
    per = finish_round_stats(state)
    alive = gs["alive"]

    if state["config"].get("focus") or rnd < 2 or len(alive) <= state["config"]["keep"]:
        return

    table = {ci: stats(per[ci]) for ci in alive}
    best = min(alive, key=lambda c: table[c][1])
    nb, mb, sb = table[best]
    keepers = []

    for ci in alive:
        n, m, s = table[ci]
        gap = (m - mb) / math.sqrt(s * s + sb * sb) if n and nb else 0.0

        if ci == best or gap < 2.0 or ci == 0:
            keepers.append(ci)

    while len(keepers) < min(state["config"]["keep"], len(alive)):
        rest = sorted((c for c in alive if c not in keepers), key=lambda c: table[c][1])
        keepers.append(rest[0])

    gs["alive"] = sorted(keepers)


def end_generation(state):
    cfg = state["config"]
    per = finish_round_stats(state)
    order = sorted(range(len(state["population"])),
                   key=lambda ci: (score(per[ci]), ci))
    survivors = [ci for ci in order if ci != 0][:cfg.get("focus") or cfg["keep"]]
    summary = []

    for ci in order:
        n, m, s = stats(per[ci])
        summary.append({"ci": ci, "params": state["population"][ci], "n": n,
                        "mean": round(m, 3), "se": round(s, 3)})

    state["log"].append({"gen": state["gen"], "summary": summary,
                         "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    state["population"] = [state["population"][ci] for ci in survivors]
    state["gen"] += 1
    state["gen_state"] = None
    return state


# ---------------------------------------------------------------- report

def hall_rows(state):
    rows = []

    for key, h in state["hall"].items():
        diffs = [g[3] for g in h["games"]]
        n, m, s = stats(diffs)
        rows.append((score(diffs), n, m, s, h["params"]))

    return sorted(rows, key=lambda r: r[0])


def report(state, rundir, top=8):
    cfg = state["config"]
    base_params = defaults()
    base_spec = spec_of(cfg["base"], cfg["movetime"], base_params)
    print(f"run {rundir}: generations finished: {state['gen']}, base {base_spec}, "
          f"movetime {cfg['movetime']} s, {cfg['max_plies']} plies")

    for rec in state["log"][-3:]:
        best = rec["summary"][0]
        print(f"  gen {rec['gen']}: best {best['mean']:+.3f} +/- {best['se']:.3f} "
              f"({best['n']} games)  control "
              + next((f"{r['mean']:+.3f} +/- {r['se']:.3f}" for r in rec["summary"] if r["ci"] == 0), "n/a"))

    print("\nhall of fame (all games ever played by a parameter set; lower = better than the baseline, "
          "ranked by mean + 1 SE):")
    rows = hall_rows(state)
    ctl = next((r for r in rows if key_of(r[4]) == key_of(base_params)), None)

    for score_, n, m, s, params in rows[:top]:
        is_ctl = key_of(params) == key_of(base_params)
        marker = "  <- control (all defaults)" if is_ctl else ""
        changed = {k: v for k, v in params.items() if v != PARAMS[k][0]}
        rel = ""

        if ctl is not None and not is_ctl:
            d = m - ctl[2]
            se = math.sqrt(s * s + ctl[3] * ctl[3])
            rel = f"  vs control {d:+.2f} +/- {se:.2f} (z {d / max(se, 1e-9):+.1f})"

        print(f"  {m:+.3f} +/- {s:.3f}  n={n:3d}{rel}  {changed or 'defaults'}{marker}")

    if ctl is not None:
        print("(the control's true value is 0: its reading is the luck of this harness, "
              "so judge a candidate by 'vs control', not by its own number)")

    cands = [r for r in rows if key_of(r[4]) != key_of(base_params) and r[1] >= 10]

    if cands:
        best = cands[0]
        spec = spec_of(cfg["base"], cfg["movetime"], best[4])
        print(f"\nsuggested: {spec}")
        print("confirm before adopting (fresh positions, full games, real time):")
        print(f'  python tools/lone_ab.py "{base_spec}" "{spec}" --positions 40 '
              f'--max-plies 400 --pool 0:{cfg["holdout"]}')
        print("(a winner picked from many candidates is partly luck: expect the confirmation "
              "to come out smaller than the number above)")


# ---------------------------------------------------------------- run

def run(args):
    from foursight.fen4 import book_positions

    os.makedirs(args.rundir, exist_ok=True)
    state = load(args.rundir) or new_state(args)
    cfg = state["config"]

    if getattr(args, "focus", 0):
        state["pending"] = {"focus": args.focus, "focus_starts": args.focus_starts}
        cfg["generations"] = max(cfg["generations"], args.generations)
        save(args.rundir, state)
    book = book_positions(args.book)
    play = play_job
    pool = None

    if args.processes > 0:
        import multiprocessing

        pool = multiprocessing.Pool(args.processes)

    base_spec = spec_of(cfg["base"], cfg["movetime"], defaults())
    print(f"base {base_spec}; {len(book)} book positions, {cfg['holdout']} held out; "
          f"pop {cfg['pop']} keep {cfg['keep']}; generations {state['gen']}/{cfg['generations']}; "
          f"stop with: create {os.path.join(args.rundir, 'STOP')}", flush=True)

    try:
        while state["gen"] < cfg["generations"]:
            rng = random.Random(f"{cfg['seed']}-{state['gen']}")

            if state["gen_state"] is None:
                state = start_generation(state, len(book), rng)
                save(args.rundir, state)

            gs = state["gen_state"]

            def cand_spec(ci):
                return spec_of(cfg["base"], cfg["movetime"], state["population"][ci])

            while gs["round"] < cfg["rounds"] and len(gs["alive"]) > 0:
                if len(gs["starts"]) < (gs["round"] + 1) * cfg["round_starts"]:
                    rrng = random.Random(f"{cfg['seed']}-{state['gen']}-{gs['round']}")
                    gs["starts"] += pick_starts(state, len(book), rrng, cfg["round_starts"])
                    save(args.rundir, state)

                jobs = jobs_for_round(state, book, base_spec, cand_spec)
                inflight = []
                print(f"gen {state['gen']} round {gs['round'] + 1}/{cfg['rounds']}: "
                      f"{len(jobs)} games, {len(gs['alive'])} candidates", flush=True)

                while (jobs or inflight):
                    while jobs and len(inflight) < max(args.processes, 1) and not stopped(args.rundir):
                        job = jobs.pop(0)

                        if pool:
                            inflight.append(pool.apply_async(play, (job,)))
                        else:
                            inflight.append(("done", play(job)))

                    if not inflight:
                        break

                    time.sleep(0.2 if pool else 0)
                    still = []

                    for item in inflight:
                        if isinstance(item, tuple):
                            tag, result = item[1]
                        elif item.ready():
                            tag, result = item.get()
                        else:
                            still.append(item)
                            continue

                        record(state, tag, result)
                        save(args.rundir, state)

                    inflight = still

                    if stopped(args.rundir) and not inflight:
                        print("STOP file found: stopped; run again to resume", flush=True)
                        return state

                gs["round"] += 1
                eliminate(state, gs["round"])
                save(args.rundir, state)

                if len(gs["alive"]) <= cfg["keep"]:
                    break

            state = end_generation(state)
            save(args.rundir, state)
            report(state, args.rundir)

            with open(os.path.join(args.rundir, "best.txt"), "w", encoding="utf-8") as f:
                rows = [r for r in hall_rows(state) if r[1] >= 10]

                for score_, n, m, s, params in rows[:5]:
                    f.write(f"{m:+.3f} +/- {s:.3f} n={n} "
                            f"{spec_of(cfg['base'], cfg['movetime'], params)}\n")

            if stopped(args.rundir):
                print("STOP file found: stopped after the generation", flush=True)
                break
    finally:
        if pool:
            pool.terminate()

    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("rundir")
    r.add_argument("--base", default="placement:auto:nobook",
                   help="spec every candidate and the baseline start from")
    r.add_argument("--movetime", type=float, default=0.5, help="seconds per move (mtX)")
    r.add_argument("--max-plies", type=int, default=250)
    r.add_argument("--pop", type=int, default=8)
    r.add_argument("--keep", type=int, default=3)
    r.add_argument("--generations", type=int, default=10)
    r.add_argument("--rounds", type=int, default=3, help="rounds per generation")
    r.add_argument("--round-starts", type=int, default=8,
                   help="new positions per round (each costs 1 + candidates games)")
    r.add_argument("--focus", type=int, default=0,
                   help="focus mode from the next generation on: no new candidates; the best FOCUS sets of the\n"
                        "hall of fame plus the control play one round of --focus-starts new positions per generation")
    r.add_argument("--focus-starts", type=int, default=24)
    r.add_argument("--holdout", type=int, default=300,
                   help="positions 0..N-1 of the book are never used here (kept for the final confirmation)")
    r.add_argument("--sigma", type=float, default=0.25, help="mutation size, shrinks 10%% a generation")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--processes", type=int, default=os.cpu_count() or 1,
                   help="0 = play in this process (tests)")
    r.add_argument("--book", default=BOOK)
    rp = sub.add_parser("report")
    rp.add_argument("rundir")
    args = ap.parse_args()

    if args.cmd == "report":
        state = load(args.rundir)

        if state is None:
            sys.exit("no state.json in " + args.rundir)

        report(state, args.rundir)
        return

    run(args)


if __name__ == "__main__":
    main()
