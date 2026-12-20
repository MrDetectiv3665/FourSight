"""
Tests for foursight.tactics.detect_piece_pressure.

Run from the project root:  python -m pytest tests/test_pressure.py -v
"""

from types import SimpleNamespace

from foursight.board import Board
from foursight.pieces import Color, Piece, PieceType
from foursight.tactics import detect_piece_pressure

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
ALL = (R, B, Y, G)


def make_game(placements, active=ALL):
    board = Board()
    for i, (color, ptype, square) in enumerate(placements):
        board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )
    return SimpleNamespace(board=board, active_players=list(active))


def pressure_on(game, square):
    """The PiecePressure for the piece on `square`, or None."""
    for p in detect_piece_pressure(game):
        if p.piece.square == square:
            return p
    return None


def squares(pieces):
    return sorted(p.square for p in pieces)


def test_starting_position_has_no_pressure():
    board = Board()
    board.load_starting_position()
    game = SimpleNamespace(board=board, active_players=list(ALL))

    assert detect_piece_pressure(game) == []


def test_single_attacker_no_defender():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
    ])
    p = pressure_on(game, "g5")

    assert squares(p.attackers) == ["d5"]
    assert p.defenders == []
    assert p.pinned is False
    assert p.pressure == 0.0


def test_defender_is_counted():
    # Blue rook on g8 defends the knight on g5 down the g-file.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.ROOK, "g8"),
    ])
    p = pressure_on(game, "g5")

    assert squares(p.attackers) == ["d5"]
    assert squares(p.defenders) == ["g8"]


def test_attackers_from_two_different_colors():
    # Red rook along rank 5, yellow bishop along j8-i7-h6-g5.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (Y, PieceType.BISHOP, "j8"),
        (B, PieceType.KNIGHT, "g5"),
    ])
    p = pressure_on(game, "g5")

    assert squares(p.attackers) == ["d5", "j8"]
    assert {a.color for a in p.attackers} == {R, Y}


def test_unattacked_piece_is_not_reported():
    # The rook only attacks the knight; the rook itself is untouched.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
    ])
    assert pressure_on(game, "d5") is None


def test_friendly_attack_is_defence_not_pressure():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (R, PieceType.KNIGHT, "g5"),
    ])
    assert pressure_on(game, "g5") is None


def test_pinned_blocker_is_flagged():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.KING, "k5"),
    ])
    p = pressure_on(game, "g5")

    assert p.pinned is True
    # The king is shielded by the knight, so it is not attacked.
    assert pressure_on(game, "k5") is None


def test_king_in_check_is_reported():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KING, "g5"),
    ])
    p = pressure_on(game, "g5")

    assert squares(p.attackers) == ["d5"]


def test_pawn_attacks_diagonal_but_not_forward():
    game = make_game([
        (R, PieceType.PAWN, "e5"),
        (B, PieceType.KNIGHT, "f6"),     # diagonal: attacked
        (B, PieceType.BISHOP, "e6"),     # straight ahead: not attacked
    ])

    assert squares(pressure_on(game, "f6").attackers) == ["e5"]
    assert pressure_on(game, "e6") is None


def test_pawn_counts_as_defender():
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.PAWN, "h4"),       # blue pawn attacks g5 and g3?
    ])
    # Blue captures are (-1,+1) and (+1,+1): from h4 (row 3, col 7)
    # that is i3 and i5, NOT g5, so this pawn does not defend g5.
    p = pressure_on(game, "g5")
    assert p.defenders == []

    # Blue pawn on f4 (row 3, col 5) attacks g3 and g5: it defends.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.PAWN, "f4"),
    ])
    p = pressure_on(game, "g5")
    assert squares(p.defenders) == ["f4"]


def test_inactive_players_neither_attack_nor_defend():
    game = make_game(
        [
            (R, PieceType.ROOK, "d5"),
            (Y, PieceType.BISHOP, "j8"),
            (B, PieceType.KNIGHT, "g5"),
        ],
        active=(R, B, G),                # yellow is out
    )
    p = pressure_on(game, "g5")

    assert squares(p.attackers) == ["d5"]
    # The yellow bishop is not a target either.
    assert pressure_on(game, "j8") is None
