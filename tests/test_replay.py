"""
Replay of a real chess.com game (played by the user as Red against three
chess.com bots) through the match engine: every move must be legal and the
final points must be the ones chess.com showed.

Run: python -m pytest tests/test_replay.py -v
"""

import os

import pytest

from foursight.match import Match
from foursight.pieces import Color
from foursight.replay import entries, parse_move, replay

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
DATA = os.path.join(os.path.dirname(__file__), "data", "user_game_1.txt")


def test_real_game_replays_to_the_points_chesscom_showed():
    match = replay(open(DATA).read())

    assert match.points == {R: 65, B: 44, Y: 1, G: 59}


def test_real_game_ends_as_it_did():
    match = replay(open(DATA).read())

    assert match.eliminated[Y] == "checkmate"      # 15..c11-d11#
    assert match.eliminated[B] == "checkmate"      # 23. Qa9-a6#
    assert match.eliminated[R] == "resign"         # 46. R


def test_entries_split_rounds_into_moves():
    assert entries("1. h2-h3 .. b9-c9 .. e13-e12 .. m6-l6\n2. d2-d4") == [
        "h2-h3", "b9-c9", "e13-e12", "m6-l6", "d2-d4",
    ]


def test_parse_move_accepts_several_spellings():
    match = Match()

    for text in ("h2-h3", "h2h3", "h2-h3+", "Nj1-i3"):
        move = parse_move(match, text)

        assert (move.from_square, move.to_square) in {("h2", "h3"), ("j1", "i3")}


def test_parse_move_rejects_illegal_and_garbage():
    match = Match()

    for text in ("h2-h6", "Nh2-h3", "hello", "", "O-O"):
        with pytest.raises(ValueError):
            parse_move(match, text)


def test_a_wrong_entry_names_the_position_in_the_error():
    with pytest.raises(ValueError, match="entry 2"):
        replay("1. h2-h3 .. b9-b3")
