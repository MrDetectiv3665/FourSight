"""
Tests for combining pins and pressure:
detect_pins_with_pressure, PiecePressure.pinned_defenders and
PiecePressure.pinned_attackers.

Run from the project root:  python -m pytest tests/test_pin_pressure.py -v

Positions use only fully playable squares (files d-k, ranks 4-11).
"""

from types import SimpleNamespace

from foursight.board import Board
from foursight.evaluation import evaluate_tactics
from foursight.pieces import Color, Piece, PieceType
from foursight.tactics import (
    detect_piece_pressure,
    detect_pins,
    detect_pins_with_pressure,
)

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
ALL = (R, B, Y, G)


def make_game(placements, active=ALL):
    board = Board()
    for i, (color, ptype, square) in enumerate(placements):
        board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )
    return SimpleNamespace(board=board, active_players=list(active))


def squares(pieces):
    return sorted(p.square for p in pieces)


def entry(game, square):
    for p in detect_piece_pressure(game):
        if p.piece.square == square:
            return p
    return None


# A red rook on d5 pins the blue knight on g5 to the blue king on k5.
PIN_BASE = [
    (R, PieceType.ROOK, "d5"),
    (B, PieceType.KNIGHT, "g5"),
    (B, PieceType.KING, "k5"),
]


# ---------------------------------------------------------------
# Pin.pressure
# ---------------------------------------------------------------

def test_detect_pins_alone_leaves_pressure_unset():
    # The default path is untouched, so the evaluator sees what it
    # saw before.
    pins = detect_pins(make_game(PIN_BASE))

    assert len(pins) == 1
    assert pins[0].pressure is None


def test_pin_pressure_is_the_pinned_pieces_pressure():
    game = make_game(PIN_BASE)

    pins = detect_pins_with_pressure(game)

    assert len(pins) == 1
    pin = pins[0]
    assert pin.pressure is not None
    assert pin.pressure.piece is pin.pinned_piece
    assert pin.attacker in pin.pressure.attackers
    assert pin.pressure.pinned is True
    assert pin.pressure.pressure == 0.0


def test_pin_pressure_lists_every_attacker_and_defender():
    game = make_game(PIN_BASE + [
        (Y, PieceType.BISHOP, "j8"),     # also attacks g5 (j8-i7-h6-g5)
        (B, PieceType.ROOK, "g8"),       # defends g5 down the g-file
    ])

    pin = detect_pins_with_pressure(game)[0]

    assert squares(pin.pressure.attackers) == ["d5", "j8"]
    assert squares(pin.pressure.defenders) == ["g8"]


def test_same_pins_with_and_without_pressure():
    game = make_game(PIN_BASE + [(Y, PieceType.BISHOP, "j8")])

    plain = detect_pins(game)
    linked = detect_pins_with_pressure(game)

    key = lambda p: (p.attacker.id, p.pinned_piece.id, p.protected_piece.id)
    assert [key(p) for p in plain] == [key(p) for p in linked]


def test_pin_on_inactive_players_piece_has_no_pressure_entry():
    # Blue is out, so its knight is not a pressure target. The pin is
    # still reported by detect_pins; only .pressure is missing.
    game = make_game(PIN_BASE, active=(R, Y, G))

    pins = detect_pins_with_pressure(game)

    assert len(pins) == 1
    assert pins[0].pressure is None


def test_starting_position_has_no_pins_or_pressure():
    board = Board()
    board.load_starting_position()
    game = SimpleNamespace(board=board, active_players=list(ALL))

    assert detect_pins_with_pressure(game) == []
    assert detect_piece_pressure(game) == []


# ---------------------------------------------------------------
# pinned_defenders
# ---------------------------------------------------------------

def test_pinned_defender_is_reported():
    # The pinned blue knight (g5) is the only defender of the blue pawn
    # on f7, which a red bishop on h9 attacks through g8.
    game = make_game(PIN_BASE + [
        (B, PieceType.PAWN, "f7"),
        (R, PieceType.BISHOP, "h9"),
    ])

    e = entry(game, "f7")

    assert squares(e.attackers) == ["h9"]
    assert squares(e.defenders) == ["g5"]
    assert squares(e.pinned_defenders) == ["g5"]
    assert e.pinned_attackers == []


def test_unpinned_defender_is_not_listed_as_pinned():
    # Same, but with the king gone the knight on g5 is not pinned.
    game = make_game([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
        (B, PieceType.PAWN, "f7"),
        (R, PieceType.BISHOP, "h9"),
    ])

    e = entry(game, "f7")

    assert squares(e.defenders) == ["g5"]
    assert e.pinned_defenders == []


def test_only_the_pinned_defender_is_flagged_when_there_are_two():
    # A second, unpinned blue defender (rook on f10 down the f-file).
    game = make_game(PIN_BASE + [
        (B, PieceType.PAWN, "f7"),
        (R, PieceType.BISHOP, "h9"),
        (B, PieceType.ROOK, "f10"),
    ])

    e = entry(game, "f7")

    assert squares(e.defenders) == ["f10", "g5"]
    assert squares(e.pinned_defenders) == ["g5"]


# ---------------------------------------------------------------
# pinned_attackers
# ---------------------------------------------------------------

def test_pinned_attacker_is_reported():
    # The pinned blue knight on g5 attacks the red pawn on f7.
    game = make_game(PIN_BASE + [(R, PieceType.PAWN, "f7")])

    e = entry(game, "f7")

    assert squares(e.attackers) == ["g5"]
    assert squares(e.pinned_attackers) == ["g5"]
    assert e.defenders == []


def test_unpinned_attacker_is_not_listed_as_pinned():
    game = make_game([
        (B, PieceType.KNIGHT, "g5"),
        (R, PieceType.PAWN, "f7"),
    ])

    e = entry(game, "f7")

    assert squares(e.attackers) == ["g5"]
    assert e.pinned_attackers == []


# ---------------------------------------------------------------
# Evaluation is unaffected
# ---------------------------------------------------------------

def test_evaluate_tactics_still_zero_with_pins_present():
    # Severity is 0.0 and pressure is 0.0, and evaluate_tactics uses
    # detect_pins, so adding this feature must not move any score.
    game = make_game(PIN_BASE)

    assert evaluate_tactics(game, R) == 0
    assert evaluate_tactics(game, B) == 0