"""
Tests for the reverse-scan is_square_attacked / is_in_check in rules.py.

The fast version looks outward from the target square. These tests
require it to agree with is_square_attacked_slow (the original
"generate every enemy attack" version) and to leave legal-move
generation unchanged.

Run from the project root:  python -m pytest tests/test_rules_attacks.py -v
"""

import random

import pytest

from foursight.board import Board
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import (
    is_in_check,
    is_square_attacked,
    is_square_attacked_slow,
)

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN

PIECE_CHOICES = [
    PieceType.PAWN, PieceType.PAWN,
    PieceType.KNIGHT, PieceType.BISHOP, PieceType.ROOK,
    PieceType.QUEEN, PieceType.DENOTED_QUEEN, PieceType.KING,
]


def make_board(placements):
    """placements: (color, type, square) or (color, type, square, dead)."""
    board = Board()
    for i, spec in enumerate(placements):
        color, ptype, square = spec[:3]
        dead = len(spec) > 3 and spec[3]
        board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  zombie=dead)
        )
    return board


def playable_squares(board):
    return [
        name for name, sq in board._squares.items() if sq.playable
    ]


def random_board(rng, piece_count):
    board = Board()
    squares = rng.sample(playable_squares(board), piece_count)

    for i, square in enumerate(squares):
        board.add_piece(
            Piece(
                id=f"p{i}",
                color=rng.choice(list(Color)),
                type=rng.choice(PIECE_CHOICES),
                square=square,
                zombie=rng.random() < 0.15,
            )
        )
    return board


# ---------------------------------------------------------------
# Hand-built cases
# ---------------------------------------------------------------

def test_rook_attacks_king_along_open_file():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KING, "d9"),
    ])
    assert is_in_check(board, B) is True


def test_blocker_prevents_check():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (Y, PieceType.KNIGHT, "d7"),
        (B, PieceType.KING, "d9"),
    ])
    assert is_in_check(board, B) is False


def test_bishop_and_queen_diagonals():
    board = make_board([
        (R, PieceType.BISHOP, "d5"),
        (B, PieceType.KING, "h9"),
    ])
    assert is_in_check(board, B) is True

    board = make_board([
        (Y, PieceType.DENOTED_QUEEN, "d5"),
        (B, PieceType.KING, "h9"),
    ])
    assert is_in_check(board, B) is True


def test_rook_does_not_attack_diagonally():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KING, "h9"),
    ])
    assert is_in_check(board, B) is False


def test_knight_check():
    board = make_board([
        (G, PieceType.KNIGHT, "f6"),
        (B, PieceType.KING, "h7"),
    ])
    assert is_in_check(board, B) is True


@pytest.mark.parametrize(
    "pawn_color, pawn_square, king_square",
    [
        (R, "e5", "f6"),   # red attacks up-left / up-right
        (R, "e5", "d6"),
        (Y, "e8", "d7"),   # yellow attacks down-left / down-right
        (Y, "e8", "f7"),
        (B, "e5", "f4"),   # blue attacks right-down / right-up
        (B, "e5", "f6"),
        (G, "h8", "g7"),   # green attacks left-down / left-up
        (G, "h8", "g9"),
    ],
)
def test_pawn_check_each_color(pawn_color, pawn_square, king_square):
    victim = B if pawn_color != B else R
    board = make_board([
        (pawn_color, PieceType.PAWN, pawn_square),
        (victim, PieceType.KING, king_square),
    ])
    assert is_in_check(board, victim) is True


def test_pawn_does_not_check_straight_ahead():
    board = make_board([
        (R, PieceType.PAWN, "e5"),
        (B, PieceType.KING, "e6"),
    ])
    assert is_in_check(board, B) is False


def test_king_adjacent_attacks():
    board = make_board([
        (R, PieceType.KING, "e5"),
        (B, PieceType.KING, "e6"),
    ])
    assert is_in_check(board, B) is True


def test_ray_does_not_pass_through_void_corner():
    # Rook on d3 would reach a3 if the corner were not void.
    board = make_board([
        (R, PieceType.ROOK, "d3"),
        (B, PieceType.KING, "a3"),   # void square, placed on purpose
    ])
    assert is_in_check(board, B) is False


# ---------------------------------------------------------------
# Fast == slow
# ---------------------------------------------------------------

def test_fast_matches_slow_on_random_boards():
    rng = random.Random(2024)

    for _ in range(40):
        board = random_board(rng, rng.randint(6, 40))

        for name in playable_squares(board):
            for color in Color:
                assert (
                    is_square_attacked(board, name, color)
                    == is_square_attacked_slow(board, name, color)
                ), f"{name} attacked by {color.name}"


def test_fast_is_in_check_matches_slow_on_random_boards():
    rng = random.Random(77)

    for _ in range(200):
        board = random_board(rng, rng.randint(4, 30))

        for color in Color:
            king = board.king_of(color)

            if king is None:
                expected = False
            else:
                expected = any(
                    is_square_attacked_slow(board, king.square, other)
                    for other in Color
                    if other != color
                )

            assert is_in_check(board, color) == expected


# ---------------------------------------------------------------
# Dead pieces (eliminated players) never attack, but still block
# ---------------------------------------------------------------

def test_dead_rook_gives_no_check():
    board = make_board([
        (R, PieceType.ROOK, "d5", True),
        (B, PieceType.KING, "d9"),
    ])
    assert is_in_check(board, B) is False
    assert is_square_attacked(board, "d9", R) is False


def test_dead_pieces_of_every_type_give_no_check():
    cases = [
        (PieceType.BISHOP, "d5", "h9"),
        (PieceType.QUEEN, "d5", "h9"),
        (PieceType.DENOTED_QUEEN, "d5", "d9"),
        (PieceType.KNIGHT, "f6", "h7"),
        (PieceType.KING, "e5", "e6"),
        (PieceType.PAWN, "e5", "f6"),
    ]
    for ptype, start, target in cases:
        board = make_board([
            (R, ptype, start, True),
            (B, PieceType.KING, target),
        ])
        assert is_in_check(board, B) is False, ptype


def test_live_piece_still_checks_when_a_dead_one_is_elsewhere():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (Y, PieceType.ROOK, "h2", True),
        (B, PieceType.KING, "d9"),
    ])
    assert is_in_check(board, B) is True


def test_dead_piece_still_blocks_a_live_attacker():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (Y, PieceType.KNIGHT, "d7", True),
        (B, PieceType.KING, "d9"),
    ])
    assert is_in_check(board, B) is False


def test_dead_piece_is_not_a_slider_for_pin_analysis():
    # Dead blue rook behind the red knight must not pin it to the king.
    from foursight.game import Game
    from foursight.rules import generate_legal_moves

    game = Game()
    for i, (color, ptype, square, dead) in enumerate([
        (R, PieceType.KING, "d5", False),
        (R, PieceType.KNIGHT, "f5", False),
        (B, PieceType.ROOK, "k5", True),
    ]):
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  zombie=dead)
        )

    knight = game.board.piece_at("f5")

    assert len(generate_legal_moves(game, knight)) > 0
