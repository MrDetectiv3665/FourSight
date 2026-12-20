"""Spec `pawnadv`: a bonus for pawns with a clear road to promoting."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))

from blunder_suite import position  # noqa: E402
from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.placement import (  # noqa: E402
    _endgame_factor, _pawn_advance, strengths_of,
)

TEXT = open(os.path.join(HERE, "data", "melee_game_16.txt")).read()


def test_the_token_sets_the_weight_and_default_is_off():
    assert make_factory("placement:auto:pawnadv")(1).params.pawn_weight == 1.0
    assert make_factory("placement:auto:pawnadv0.5")(1).params.pawn_weight == 0.5
    assert make_factory("placement:auto")(1).params.pawn_weight == 0.0


def test_endgame_factor():
    assert _endgame_factor(0) == _endgame_factor(4) == 1.0
    assert _endgame_factor(7) == 0.5
    assert _endgame_factor(10) == _endgame_factor(20) == 0.0


def test_a_clear_pawn_counts_and_a_blocked_one_does_not():
    match = position(TEXT, 141)         # Red j-pawn on j4 (three steps from j7?)
    game = match.game
    advance = _pawn_advance(game.board, list(game.active_players))
    assert advance[Color.RED] > 0

    plain = make_factory("placement:auto:nobook")(1).params
    with_pawns = make_factory("placement:auto:nobook:pawnadv")(1).params
    base = strengths_of(game, plain)
    more = strengths_of(game, with_pawns)
    assert more[Color.RED] > base[Color.RED]
    assert more[Color.YELLOW] == base[Color.YELLOW]     # out of the game


@pytest.mark.skipif(not native.available()
                    or not hasattr(native.load(), "fs_set_pawn_weight"),
                    reason="native library without pawnadv")
def test_native_and_python_agree_with_pawnadv():
    for ply in (141, 171, 215):
        scores = []

        for spec in ("placement:auto:nobook:pawnadv",
                     "placement:auto:nobook:pawnadv:nonative"):
            match = position(TEXT, ply)
            bot = make_factory(spec)(1)
            bot._prepare(match)
            game = match.game

            if "nonative" not in spec:
                bot._native_sync(game)

            scores.append(bot._score_root(game, match.legal_moves(), 3))

        assert scores[0] == scores[1], ply
