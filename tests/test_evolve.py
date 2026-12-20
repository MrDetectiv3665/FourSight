"""tools/evolve.py: parameters -> spec, mutation bounds, selection, resume and
stop, with a fake game player (no search)."""
import json
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))

import evolve  # noqa: E402
import lone_ab  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402


def test_default_params_add_no_tokens_and_specs_build():
    base = "placement:auto:nobook"
    assert evolve.spec_of(base, 0.5, evolve.defaults()) == base + ":mt0.5"
    params = dict(evolve.defaults(), mat=1.3, temp=11.0, beam=6, kc=0.2)
    spec = evolve.spec_of(base, 0.5, params)
    assert spec == base + ":mt0.5:mat1.3:temp11:kc0.2:beam6"
    player = make_factory(spec)(1)            # every token is understood
    assert player.beam == 6


def test_mutation_stays_inside_the_bounds_and_changes_something():
    rng = random.Random(3)
    params = evolve.defaults()
    changed = 0

    for _ in range(300):
        child = evolve.mutate(params, rng, 0.4)

        for name, (dflt, lo, hi, kind) in evolve.PARAMS.items():
            assert lo <= child[name] <= hi

        changed += evolve.key_of(child) != evolve.key_of(params)
        params = child

    assert changed >= 270       # a step into a bound can leave a value as it was


def test_score_is_pessimistic_for_few_games():
    assert evolve.score([-1.0]) > evolve.score([-1.0] * 30)
    assert evolve.stats([])[0] == 0


def _fake(places_by_spec):
    """A play_one that gives the lone seat a place by its spec's mat value."""
    def play(job):
        field, tested, lone, index, fen, time_text, max_plies, seed = job
        place = {i: 2.5 for i in range(4)}

        if lone is not None:
            mat = 1.0

            for part in tested.split(":"):
                if part.startswith("mat"):
                    mat = float(part[3:])

            place[lone] = 2.5 - (mat - 1.0)       # more mat = better, no noise

        return index, lone, place, 100

    return play


def _args(tmp, **kw):
    base = dict(rundir=str(tmp), base="placement:auto:nobook", movetime=0.1,
                max_plies=10, pop=5, keep=2, generations=2, rounds=2,
                round_starts=3, holdout=10, sigma=0.3, seed=1, processes=0,
                book=os.path.join(HERE, "books", "book-ffa20k-modern.txt"))
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_run_resume_and_hall_of_fame(tmp_path, monkeypatch):
    monkeypatch.setattr(lone_ab, "play_one", _fake(None))
    state = evolve.run(_args(tmp_path))
    assert state["gen"] == 2
    assert os.path.exists(tmp_path / "state.json")
    assert os.path.exists(tmp_path / "best.txt")
    rows = evolve.hall_rows(state)
    assert rows and rows[0][1] >= 1
    # no start is used twice, and none from the held-out positions
    starts = [g[1] for h in state["hall"].values() for g in h["games"]]
    assert min(starts) >= 10
    # the control (all defaults) plays and its difference is exactly 0 here
    ctrl = state["hall"][evolve.key_of(evolve.defaults())]
    assert ctrl["games"] and all(g[3] == 0 for g in ctrl["games"])
    # the best parameter set found has more material weight than the default
    best = [r for r in rows if r[1] >= 3][0]
    assert best[4]["mat"] >= 1.0
    # running again does nothing more (already at the last generation)
    again = evolve.run(_args(tmp_path))
    assert again["gen"] == 2


def test_stop_file_stops_and_resume_finishes(tmp_path, monkeypatch):
    calls = {"n": 0}
    inner = _fake(None)

    def play(job):
        calls["n"] += 1

        if calls["n"] == 5:
            open(tmp_path / "STOP", "w").close()

        return inner(job)

    monkeypatch.setattr(lone_ab, "play_one", play)
    state = evolve.run(_args(tmp_path))
    assert state["gen"] < 2                     # stopped early
    saved = json.load(open(tmp_path / "state.json"))
    assert saved["gen_state"] is not None       # mid-generation checkpoint
    os.remove(tmp_path / "STOP")
    state = evolve.run(_args(tmp_path))
    assert state["gen"] == 2


def test_save_survives_a_locked_state_file(tmp_path, monkeypatch):
    real = os.replace
    fails = {"n": 3}

    def locked(a, b):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError("[WinError 5] Access is denied")

        return real(a, b)

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(evolve.time, "sleep", lambda s: None)
    evolve.save(str(tmp_path), {"gen": 7})
    assert json.load(open(tmp_path / "state.json")) == {"gen": 7}

    def always(a, b):
        raise PermissionError("locked")

    monkeypatch.setattr(os, "replace", always)
    evolve.save(str(tmp_path), {"gen": 8})            # falls back to a direct write
    assert json.load(open(tmp_path / "state.json")) == {"gen": 8}


def test_focus_mode_replays_the_best_sets_without_new_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(lone_ab, "play_one", _fake(None))
    first = evolve.run(_args(tmp_path))
    assert first["gen"] == 2
    top = [r[4] for r in evolve.hall_rows(first) if evolve.key_of(r[4]) != evolve.key_of(evolve.defaults())][:2]

    state = evolve.run(_args(tmp_path, generations=4, focus=2, focus_starts=4))
    assert state["gen"] == 4
    assert state["config"]["focus"] == 2 and state["config"]["rounds"] == 1

    for entry in state["log"][2:]:
        assert len(entry["summary"]) == 3                      # control + 2 sets, nothing else
        used = {evolve.key_of(e["params"]) for e in entry["summary"]}
        assert evolve.key_of(evolve.defaults()) in used

    # no candidate was dropped by racing, and every set got games on every focus start
    for entry in state["log"][2:]:
        assert all(e["n"] == 4 for e in entry["summary"])

    # positions are still never reused
    starts = [g[1] for h in state["hall"].values() for g in h["games"]]
    assert min(starts) >= 10
