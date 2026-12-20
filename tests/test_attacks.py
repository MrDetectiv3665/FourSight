"""
Tests for foursight.attacks.attacked_squares.

Run from the project root:  python -m pytest tests/test_attacks.py -v
"""

import random
from types import SimpleNamespace

from foursight.attacks import attacked_squares
from foursight.board import Board
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


def make_board(placements):
    board = Board()
    for i, (color, ptype, square) in enumerate(placements):
        board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )
    return board


def attacks(board, square):
    return set(attacked_squares(board, board.piece_at(square)))


# ---------------------------------------------------------------
# Sliders
# ---------------------------------------------------------------

def test_rook_includes_friendly_blocker_but_not_beyond():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (R, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    a = attacks(board, "d5")

    assert {"e5", "f5", "g5"} <= a      # g5 is defended
    assert "h5" not in a and "k5" not in a


def test_rook_includes_enemy_blocker_but_not_beyond():
    board = make_board([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    a = attacks(board, "d5")

    assert "g5" in a
    assert "h5" not in a and "k5" not in a


def test_slider_stops_at_void_squares():
    board = make_board([(R, PieceType.ROOK, "d3")])
    a = attacks(board, "d3")

    assert "c3" not in a and "b3" not in a and "a3" not in a
    assert "d1" in a and "d2" in a      # file d below is playable


def test_bishop_diagonal_and_blocking():
    board = make_board([
        (R, PieceType.BISHOP, "d5"),
        (B, PieceType.PAWN, "f7"),
    ])
    a = attacks(board, "d5")

    assert {"e6", "f7"} <= a
    assert "g8" not in a


def test_queen_and_denoted_queen_attack_like_rook_plus_bishop():
    board = make_board([
        (R, PieceType.QUEEN, "d5"),
        (B, PieceType.DENOTED_QUEEN, "h9"),
    ])
    q = attacks(board, "d5")
    dq = attacks(board, "h9")

    assert {"d6", "e5", "e6", "c4"} <= q        # rook + bishop rays
    assert {"h8", "g9", "g8", "i10"} <= dq


# ---------------------------------------------------------------
# Jumpers and steppers
# ---------------------------------------------------------------

def test_knight_skips_void_squares():
    # d4 is next to the a1-c3 corner: c2 and b3 are void.
    board = make_board([(R, PieceType.KNIGHT, "d4")])

    assert attacks(board, "d4") == {"e6", "c6", "e2", "f5", "b5", "f3"}


def test_knight_attacks_friendly_squares_too():
    board = make_board([
        (R, PieceType.KNIGHT, "e5"),
        (R, PieceType.PAWN, "f7"),
    ])
    assert "f7" in attacks(board, "e5")


def test_king_attacks_all_neighbors_including_friendly():
    board = make_board([
        (R, PieceType.KING, "h5"),
        (R, PieceType.PAWN, "h6"),
    ])
    assert attacks(board, "h5") == {
        "g4", "h4", "i4", "g5", "i5", "g6", "h6", "i6",
    }


# ---------------------------------------------------------------
# Pawns: diagonals only, regardless of occupancy
# ---------------------------------------------------------------

def test_red_pawn_attacks_forward_diagonals_not_forward_square():
    board = make_board([(R, PieceType.PAWN, "e5")])
    assert attacks(board, "e5") == {"d6", "f6"}


def test_yellow_pawn_attacks():
    board = make_board([(Y, PieceType.PAWN, "e8")])
    assert attacks(board, "e8") == {"d7", "f7"}


def test_blue_pawn_attacks():
    board = make_board([(B, PieceType.PAWN, "e5")])
    assert attacks(board, "e5") == {"f4", "f6"}


def test_green_pawn_attacks():
    board = make_board([(G, PieceType.PAWN, "h8")])
    assert attacks(board, "h8") == {"g7", "g9"}


def test_pawn_defends_friendly_piece_on_diagonal():
    board = make_board([
        (R, PieceType.PAWN, "e5"),
        (R, PieceType.KNIGHT, "f6"),
    ])
    assert "f6" in attacks(board, "e5")


# ---------------------------------------------------------------
# Cross-check against movegen.generate_moves
# ---------------------------------------------------------------

def _consistent(board):
    """
    For every piece, attacked_squares must agree with generate_moves:
      - non-pawns: attacked squares that are empty or enemy-occupied
        == the move targets
      - pawns: attacked squares holding an enemy == the capture targets
    """
    for piece in list(board.pieces()):
        att = set(attacked_squares(board, piece))
        moves = generate_moves(board, piece)

        if piece.type == PieceType.PAWN:
            expected = {
                m.to_square for m in moves if m.captured_piece is not None
            }
            actual = {
                s for s in att
                if board.piece_at(s) is not None
                and board.piece_at(s).color != piece.color
            }
        else:
            expected = {m.to_square for m in moves}
            actual = {
                s for s in att
                if board.piece_at(s) is None
                or board.piece_at(s).color != piece.color
            }

        assert actual == expected, (
            f"{piece.id} on {piece.square}: "
            f"attacks-only {sorted(actual - expected)}, "
            f"moves-only {sorted(expected - actual)}"
        )


def test_matches_movegen_in_starting_position():
    board = Board()
    board.load_starting_position()
    _consistent(board)


def test_matches_movegen_across_random_playout():
    rng = random.Random(1234)
    board = Board()
    board.load_starting_position()
    colors = [R, B, Y, G]

    for ply in range(400):
        color = colors[ply % 4]
        candidates = [
            m
            for p in list(board.pieces_of_color(color))
            for m in generate_moves(board, p)
        ]
        if not candidates:
            continue

        move = rng.choice(candidates)

        if move.captured_piece is not None:
            board.remove_piece(move.to_square)
        board.move_piece(move.from_square, move.to_square)

        _consistent(board)
