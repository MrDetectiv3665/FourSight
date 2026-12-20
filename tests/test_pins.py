"""
Tests for foursight.tactics.detect_pins.

Place this file at tests/test_pins.py and run with:  pytest tests/test_pins.py -v

Geometry reminder (from board.py):
    - 14x14 board, files a-n (col 0-13), ranks 1-14 (row 0-13)
    - void corners: a1-c3, a12-c14, l1-n3, l12-n14
    - ranks 4-11 and files d-k are fully playable, so the test lines
      below (rank 5, and the f7/h9 diagonal) never touch a void square
"""

from types import SimpleNamespace

import pytest

from foursight.board import Board
from foursight.pieces import Color, Piece, PieceType
from foursight.tactics import detect_pins

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
ALL = (R, B, Y, G)


def make_game(placements, active=ALL):
    """
    Build a minimal game stand-in. detect_pins only touches
    game.board and game.active_players, so a Game object is not needed.

    placements: list of (color, piece_type, square)
    """
    board = Board()
    for i, (color, ptype, square) in enumerate(placements):
        board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )
    return SimpleNamespace(board=board, active_players=list(active))


# ---------------------------------------------------------------
# Core pin categories
# ---------------------------------------------------------------

def test_rook_pins_knight_to_king_is_absolute():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    pins = detect_pins(game)

    assert len(pins) == 1
    pin = pins[0]
    assert pin.attacker.square == "d5"
    assert pin.pinned_piece.square == "g5"
    assert pin.protected_piece.square == "k5"
    assert pin.absolute is True
    assert pin.target_is_original_queen is False


def test_bishop_pins_knight_to_king_is_absolute():
    game = make_game([
        (R, PieceType.BISHOP, "d5"),
        (B, PieceType.KNIGHT, "f7"),
        (B, PieceType.KING, "h9"),
    ])
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].absolute is True
    assert pins[0].pinned_piece.square == "f7"
    assert pins[0].protected_piece.square == "h9"


def test_rook_pins_knight_to_original_queen():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.QUEEN, "k5"),
    ])
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].absolute is False
    assert pins[0].target_is_original_queen is True


def test_queen_pins_bishop_to_rook_is_relative():
    game = make_game([
        (R, PieceType.QUEEN, "d5"),
        (B, PieceType.BISHOP, "g5"),
        (B, PieceType.ROOK, "k5"),
    ])
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].absolute is False
    assert pins[0].target_is_original_queen is False


def test_promoted_queen_target_is_relative_not_original_queen():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.DENOTED_QUEEN, "k5"),
    ])
    game.board.piece_at("k5").promoted = True
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].absolute is False
    assert pins[0].target_is_original_queen is False


def test_denoted_queen_acts_as_a_slider_attacker():
    game = make_game([
        (R, PieceType.DENOTED_QUEEN, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].absolute is True


# ---------------------------------------------------------------
# Things that must NOT be pins
# ---------------------------------------------------------------

def test_friendly_first_piece_is_not_a_pin():
    # Red's own knight sits between red rook and blue king.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (R, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    assert detect_pins(game) == []


def test_different_colors_behind_blocker_is_not_a_pin():
    # Blue knight, then a yellow rook, then a blue king.
    # Second piece belongs to a different player than the blocker.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (Y, PieceType.ROOK, "i5"),
        (B, PieceType.KING, "k5"),
    ])
    assert detect_pins(game) == []


def test_two_blockers_do_not_pin_to_king_behind_them():
    # knight, then bishop, then king: the knight is "pinned" to the
    # bishop only. The king must never appear as a protected piece.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.BISHOP, "i5"),
        (B, PieceType.KING, "k5"),
    ])
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].protected_piece.type == PieceType.BISHOP
    assert all(p.protected_piece.type != PieceType.KING for p in pins)


def test_pawn_behind_blocker_is_not_a_pin_target():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.PAWN, "i5"),
        (B, PieceType.KING, "k5"),
    ])
    assert detect_pins(game) == []


def test_nonslider_attacker_creates_no_pin():
    game = make_game([
        (R, PieceType.KNIGHT, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    assert detect_pins(game) == []


def test_king_in_front_is_not_a_pin():
    """
    Rook attacks the blue KING first, with a blue rook behind it.
    That is check / a skewer, not a pin: nothing is pinned, the king
    is attacked directly.

    EXPECTED TO FAIL against the current detect_pins(): it only checks
    that the first piece is an enemy, so it reports pinned_piece=king.
    Fix: add `if first_piece.type == PieceType.KING: break` where
    first_piece is assigned.
    """
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KING, "g5"),
        (B, PieceType.ROOK, "k5"),
    ])
    assert detect_pins(game) == []


# ---------------------------------------------------------------
# Pins change when pieces move
# ---------------------------------------------------------------

def _pin_position():
    return make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])


def test_pin_disappears_when_blocker_leaves_the_ray():
    game = _pin_position()
    assert len(detect_pins(game)) == 1

    game.board.move_piece("g5", "g6")  # off rank 5

    # Now the rook attacks the king directly. That is check, not a pin.
    assert detect_pins(game) == []


def test_pin_remains_when_blocker_moves_along_the_ray():
    game = _pin_position()

    game.board.move_piece("g5", "h5")  # still between rook and king
    pins = detect_pins(game)

    assert len(pins) == 1
    assert pins[0].pinned_piece.square == "h5"
    assert pins[0].absolute is True


# ---------------------------------------------------------------
# Geometry, uniqueness, active players, starting position
# ---------------------------------------------------------------

def test_ray_stops_at_void_squares():
    """
    Pieces are placed directly on void squares (add_piece does not
    validate playability) so that, if the void check were missing, the
    rook on d3 would scan west through c3 and find a pin.
    """
    game = make_game([
        (R, PieceType.ROOK, "d3"),
        (B, PieceType.KNIGHT, "b3"),   # void
        (B, PieceType.KING, "a3"),     # void
    ])
    assert detect_pins(game) == []


def test_each_pin_is_reported_once():
    game = make_game([
        (R, PieceType.QUEEN, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    pins = detect_pins(game)
    keys = [
        (p.attacker.id, p.pinned_piece.id, p.protected_piece.id)
        for p in pins
    ]
    assert len(keys) == len(set(keys)) == 1


def test_inactive_player_attackers_are_ignored():
    game = make_game(
        [
            (R, PieceType.ROOK, "d5"),
            (B, PieceType.KNIGHT, "g5"),
            (B, PieceType.KING, "k5"),
        ],
        active=(B, Y, G),  # red is out
    )
    assert detect_pins(game) == []


def test_starting_position_has_no_pins():
    board = Board()
    board.load_starting_position()
    game = SimpleNamespace(board=board, active_players=list(ALL))

    pins = detect_pins(game)

    for pin in pins:
        print(
            pin.attacker.square, "pins", pin.pinned_piece.square,
            "to", pin.protected_piece.square,
        )
    assert pins == []


def test_dead_piece_between_slider_and_king_is_not_pinned():
    board = Board()
    for i, (color, ptype, square, dead) in enumerate([
        (R, PieceType.ROOK, "d5", False),
        (B, PieceType.KNIGHT, "g5", True),    # eliminated player's piece
        (B, PieceType.KING, "k5", False),
    ]):
        board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  zombie=dead)
        )
    game = SimpleNamespace(board=board, active_players=list(ALL))

    assert detect_pins(game) == []
