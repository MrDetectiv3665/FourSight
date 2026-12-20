"""Parity of the pure-Python opponent model (foursight.oppmodel) with the numpy
pipeline that trained it (tools/opp_calibrate.py). Needs data/opp_model.json
and data/opp_moves2.pkl (not shipped in the zip: skipped without them)."""
import json
import os
import pickle
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
MODEL = os.path.join(ROOT, "data", "opp_model.json")
DATA = os.path.join(ROOT, "data", "opp_moves2.pkl")


def test_flat_distribution_sums_to_one():
    if not os.path.exists(MODEL):
        pytest.skip("no model")
    from foursight import oppmodel
    m = oppmodel.load()
    p = m.probabilities([[0.0] * len(m.w) for _ in range(5)])
    assert abs(sum(p) - 1) < 1e-9 and len(p) == 5


def test_top_map_is_monotone_and_bounded():
    if not os.path.exists(MODEL):
        pytest.skip("no model")
    from foursight import oppmodel
    m = oppmodel.load()
    qs = [m.top_map(i / 100) for i in range(101)]
    assert all(b >= a - 1e-12 for a, b in zip(qs, qs[1:]))
    assert 0.001 <= min(qs) and max(qs) <= 0.999


@pytest.mark.skipif(not (os.path.exists(MODEL) and os.path.exists(DATA)), reason="needs data")
def test_parity_with_numpy_pipeline():
    import numpy as np
    from sklearn.isotonic import IsotonicRegression
    from opp_calibrate import make_features
    from opp_model import history_features
    from foursight import oppmodel

    d = json.load(open(MODEL))
    names = pickle.load(open(DATA, "rb"))["names"]
    rows = pickle.load(open(DATA, "rb"))["rows"][:3000]
    history_features(rows, names)
    scale = np.array(d["scale"])
    feats = make_features(names, scale)
    w = np.array(d["weights"])
    iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(d["map_x"], d["map_y"])
    m = oppmodel.OppModel(d)
    last = {}
    worst = 0.0
    n = 0

    for r in rows[:600]:
        key = (r["game"], r["color"])
        prev = last.get(key)
        r["h"][:, 2] = 0.0                     # the pure-Python model does not keep it
        ref = feats(r)
        mine = m.features(r["x"].astype(float).tolist(), prev, r["e"].astype(float).tolist(), r["ply"])
        assert np.abs(np.array(mine) - ref).max() < 1e-4
        s = ref @ w
        p = np.exp(s - s.max()); p /= p.sum()
        t = int(np.argmax(p))
        q = float(np.clip(iso.predict([p[t]])[0], 0.001, 0.999))
        want = p * (1 - q) / max(1 - p[t], 1e-9)
        want[t] = q
        got = np.array(m.probabilities(mine))
        worst = max(worst, np.abs(got - want).max())
        n += 1
        x = r["x"][r["chosen"]]
        kinds = [names.index(k) for k in names if k.startswith("k_")]
        last[key] = (int(np.argmax(x[kinds])), float(x[names.index("live_victim")]))

    assert n and worst < 1e-4
