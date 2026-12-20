"""
Tests for escape_threats in capture resolution (search.quiesce): a threatened
piece whose owner moves before the attacker does is not counted as won.

Run from the project root:  python -m pytest tests/test_escape_threats.py -v
"""

from foursight.pieces import Color, PieceType
from foursight.search import most_threatened, quiesce
from tests.test_quiescence import game_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType

# Blue to move; the green bishop on e7 attacks the blue knight on d6, but
# Blue (and Yellow) move before Green does.
THREAT = [
    (R, P.KING, "g1"),
    (B, P.KING, "a8"), (B, P.KNIGHT, "d6"),
    (Y, P.KING, "j14"), (G, P.KING, "n10"), (G, P.BISHOP, "e7"),
]


def green_total(game):
    game.q_breadth = 8

    return quiesce(game, 3).players[G].total()


def test_with_the_assumption_the_knight_has_moved_away():
    on = game_from(THREAT, turn=B)
    on.escape_threats = True
    off = game_from(THREAT, turn=B)
    off.escape_threats = False

    assert green_total(on) < green_total(off)      # (Green's total)


def test_the_escape_marks_are_cleaned_up():
    game = game_from(THREAT, turn=B)
    game.escape_threats = True
    green_total(game)

    assert game.escaped == set()


def test_most_threatened_picks_the_piece_that_would_be_lost():
    game = game_from(THREAT, turn=B)

    piece = most_threatened(game, B)

    assert piece is not None and piece.square == "d6"
    assert most_threatened(game, G) is None
