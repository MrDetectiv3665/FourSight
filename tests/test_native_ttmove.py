"""`ttmove`: the library puts a node's remembered best move first before the
beam (native only, off by default)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "tools"))

from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402

pytestmark = pytest.mark.skipif(not native.available(),
                                reason="native library not built")


def test_token_sets_the_flag_and_default_is_off():
    assert make_factory("placement:auto:ttmove")(1).tt_move is True
    assert make_factory("placement:auto")(1).tt_move is False


def test_ttmove_runs_native_without_fallback_and_scores_every_move():
    import equiv_check as eq
    import native_check_m3 as m3

    seen = 0

    for path, count in eq.positions(1, 7):
        made = m3.setup(path, count)

        if made is None:
            continue

        bot, match, game, moves = made
        game.beam = 6
        assert native.unsupported(game) is None      # no silent fallback
        ng = native.NativeGame(game)
        out = {}

        for flag in (False, True):
            game.tt_move = flag
            ng.sync(game)

            for d in (1, 2, 3):                      # iterative deepening
                scores, stats = ng.score_root(moves, d, 0.0)

            out[flag] = (scores, stats["nodes"])

        # same root moves scored; the tree only differs when a remembered
        # best move was outside the beam, so the node count may be equal
        assert len(out[True][0]) == len(out[False][0])
        assert out[True][1] > 0
        seen += 1

    assert seen >= 3
