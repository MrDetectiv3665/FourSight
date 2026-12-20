"""`mindN`: with a fixed move time the search finishes depth N even when the
predictor says it will not fit (Blue game 1, rounds 26 and 42 need depth 5)."""
import os, sys
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
from foursight import native
from foursight.botspecs import make_factory
from blunder_suite import position

pytestmark = pytest.mark.skipif(not native.available(), reason="native library not built")
TEXT = open(os.path.join(ROOT, "tests", "data", "melee_blue_1.txt")).read()


def test_mindN_parses():
    assert make_factory("placement:auto:mind5")(1).min_depth == 5
    assert make_factory("placement:auto:mind3")(1).min_depth == 3
    assert make_factory("placement:auto")(1).min_depth == 0


def test_mind5_reaches_depth_5_and_avoids_the_mating_check():
    def run(spec):
        b = make_factory(spec)(1)
        d = b.choose(position(TEXT, 165), None)
        return b.last_search["depth"], d.action.from_square + d.action.to_square
    depth, move = run("placement:auto:noclaim:exactend:mt5")
    assert depth == 4 and move == "c8g4"
    depth, move = run("placement:auto:noclaim:exactend:mt5:mind5")
    assert depth >= 5 and move != "c8g4"
