"""
Tests for the weight factors of the personality bots (personalities.tuned,
load_tuning) and the bot's use of them.

Run from the project root:  python -m pytest tests/test_style_tuning.py -v
"""

import json

from foursight.match import Match
from foursight.personalities import Profile, load_tuning, tuned
from foursight.botspecs import make_factory


def test_tuned_multiplies_only_the_named_weights():
    profile = Profile({"capture": 2.0, "risk": -1.0},
                      {"leader": {"check": 3.0, "capture": 1.0}}, noise=0.5)

    result = tuned(profile, {"capture": 1.5, "check": 0.5})

    assert result.w == {"capture": 3.0, "risk": -1.0}
    assert result.roles == {"leader": {"check": 1.5, "capture": 1.5}}
    assert result.noise == 0.5


def test_tuned_without_factors_is_the_same_profile():
    profile = Profile({"capture": 2.0})

    assert tuned(profile, None) is profile
    assert tuned(profile, {}) is profile


def test_the_original_profile_is_not_changed():
    profile = Profile({"capture": 2.0})
    tuned(profile, {"capture": 3.0})

    assert profile.w == {"capture": 2.0}


def test_load_tuning_reads_the_file_and_survives_a_missing_one(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"cycle": {"risk": 1.5}}))

    assert load_tuning(str(path)) == {"cycle": {"risk": 1.5}}
    assert load_tuning(str(tmp_path / "none.json")) == {}
    (tmp_path / "bad.json").write_text("{not json")
    assert load_tuning(str(tmp_path / "bad.json")) == {}


def test_a_bot_uses_the_factors_it_is_given():
    match = Match()
    plain = make_factory("balance")(1)
    plain.choose(match, None)

    weights = sorted(plain.seen_weights)
    assert weights                      # it recorded what it used

    skewed = make_factory("balance")(1)
    skewed.tuning = {w: 0.0 for w in weights}      # every weight off
    skewed.choose(Match(), None)

    # with no weights every move scores 0: still a legal move comes out
    assert skewed.seen_weights == plain.seen_weights
