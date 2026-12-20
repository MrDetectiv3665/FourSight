"""`threat`: quiet moves that leave the next players few safe replies."""
import pytest

from foursight.botspecs import make_factory
from foursight.pieces import Color
from foursight import threat as th
from tools.blunder_suite import position

TEXT = None


def _pos():
    global TEXT
    if TEXT is None:
        with open("tests/data/melee_yellow_2.txt") as f:
            TEXT = f.read()
    return position(TEXT, 281)


def test_token_parses():
    p = make_factory("placement:auto:threat")(1)
    assert p.threat is True
    assert make_factory("placement:auto")(1).threat is False


def test_ra8_threat_share_against_green():
    m = _pos()
    g, me = m.game, m.turn
    ra8 = [x for x in __import__("foursight.rules", fromlist=["x"]).generate_all_legal_moves(g, me)
           if x.from_square + x.to_square == "a7a8"][0]
    before = len(g.history)
    share = th.threat_share(g, me, ra8, Color.GREEN)
    assert len(g.history) == before
    assert share is not None and share >= 0.8
