"""Spec `noclaim`: below the root only the root player may claim the win."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))

from blunder_suite import position  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.treerules import claim_position  # noqa: E402

TEXT = open(os.path.join(HERE, "data", "melee_game_16.txt")).read()


def _blue_to_move_game():
    # melee game 16, ply 142: Red 32, Blue 57 (it mated Green and Yellow):
    # Blue leads by 25 and may claim the win
    match = position(TEXT, 142)
    game = match.game
    game.points = dict(match.points)

    return match, game


def test_an_opponent_claim_can_be_switched_off():
    _match, game = _blue_to_move_game()
    assert game.turn is Color.BLUE
    game.root_color = Color.RED
    assert claim_position(game) is not None

    game.no_claim = True
    assert claim_position(game) is None

    game.root_color = Color.BLUE        # the root player may still claim
    assert claim_position(game) is not None


def test_the_token_is_parsed_and_the_search_is_not_flat():
    match = position(TEXT, 141)         # Red to move, 25 behind
    values = {}

    for spec in ("placement:auto:nobook:mt1:nonative",
                 "placement:auto:nobook:mt1:nonative:noclaim"):
        bot = make_factory(spec)(1)
        bot.choose(match, None)
        values[spec] = max(v for v in bot.last_raw if v > -1e9)
        match = position(TEXT, 141)

    flat, real = values.values()
    assert flat < -1.999                # every line ends as a claimed 2nd
    assert -1.99 < real                 # the real estimate (about -1.93)
