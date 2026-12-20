"""`mind3`: the time predictor may not stop the deepening before depth 3 while
under half the budget is spent (melee game 2, ply 61)."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.replay import replay  # noqa: E402

pytestmark = pytest.mark.skipif(not native.available(), reason="native library not built")


class _Stop(Exception):
    pass


def _position(plies):
    match = Match(walking_king_random=False)

    def on_entry(number, entry, m):
        if len(m.game.history) >= plies:
            raise _Stop

    try:
        replay(open(os.path.join(ROOT, "tests", "data", "melee_game_2.txt")).read(), match, on_entry)
    except _Stop:
        pass

    return match


def _slow_second_depth(player):
    """A fake clock on which depth 2 takes 0.43 s and the others little, as on
    the user's machine at that move."""
    clock = [0.0]
    cost = {1: 0.015, 2: 0.43, 3: 0.1, 4: 0.2}
    real = player._root_scores

    def scores(game, moves, depth):
        out = real(game, moves, depth)
        clock[0] += cost.get(depth, 0.3)
        return out

    player.timer = lambda: clock[0]
    player._root_scores = scores


def _depth_reached(spec):
    match = _position(60)
    player = make_factory(spec)(1)
    _slow_second_depth(player)
    player.choose(match, None)

    return player.last_search["depth"], player.last_search["stop"]


def test_default_stops_at_depth_2_on_a_slow_second_depth():
    assert _depth_reached("placement:auto")[0] == 2


def test_mind3_goes_on_to_depth_3():
    depth, _stop = _depth_reached("placement:auto:mind3")
    assert depth >= 3


def test_token_sets_the_parameter_and_default_is_off():
    assert make_factory("placement:auto:mind3")(1).min_depth == 3
    assert make_factory("placement:auto")(1).min_depth == 0


def test_savecap_takes_the_queen_instead_of_the_rook():
    """Melee game 2, ply 65 (index 64): fxg4 wins a rook, Nc4xb6 a queen. The
    savethreat penalty (a knight left attacked, 0.225) reversed the order;
    `savecap` nets it against what the move captures."""
    from foursight.match import move_key

    def play(spec):
        match = _position(64)
        player = make_factory(spec)(1)
        d = player.choose(match, None)

        return move_key(d.action)[:2]

    assert play("placement:auto") == ("f3", "g4")            # the game's move
    assert play("placement:auto:savecap") == ("c4", "b6")
    assert play("placement:auto:nosave") == ("c4", "b6")
