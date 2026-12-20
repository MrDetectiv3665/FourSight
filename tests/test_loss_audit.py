"""tools/loss_audit.py: the mechanism rules and the tag reader (no search needed)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import loss_audit as la  # noqa: E402
from foursight.pieces import Color, PieceType  # noqa: E402


def ply(color, cap_color=None, cap_type=PieceType.PAWN, events=()):
    return dict(ply=0, color=color, piece="x", to="a1", cap_color=cap_color,
                cap_zombie=False, cap_type=cap_type, events=list(events))


def test_mechanisms():
    me = Color.RED
    plies = [ply(me)] + [ply(Color.BLUE)] * 3
    base = dict(moved="N1", h0={}, h1={})
    assert la.mechanism(dict(base, h1={"N1": 3}), me, plies, 0, None) == "moved"
    assert la.mechanism(dict(base, h1={"B2": 3}), me, plies, 0, None) == "exposed"
    assert la.mechanism(dict(base, h0={"B2": 3}, h1={"B2": 3}), me, plies, 0, None) == "ignored"
    lost = [ply(me), ply(Color.BLUE, cap_color=me)]
    assert la.mechanism(base, me, lost, 0, None) == "tactic"
    assert la.mechanism(base, me, plies, 0, None) == "other"
    mate = [ply(me), ply(Color.BLUE, events=[("eliminated", me, "checkmate")])]
    assert la.mechanism(dict(base, h1={"N1": 3}), me, mate, 0, None) == "king"


def test_search_tags():
    t = {"SearchRed": "1:d5 b8.76 u4.21 P36 r60.0; 29:d4 b17.97 u17.99 T r44.9; 183:d0 u0.01 r44.3"}
    rows = la.search_tags(t)[Color.RED]
    assert rows[1] == (5, False, 60.0) and rows[29] == (4, True, 44.9) and rows[183][0] == 0
