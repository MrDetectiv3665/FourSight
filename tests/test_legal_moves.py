"""
Tests for the pin-aware generate_legal_moves / generate_all_legal_moves.

The fast version skips make/undo for moves that cannot expose the
mover's king. These tests require it to return exactly the same moves
as the original make/undo version (generate_all_legal_moves_slow),
and spell out the rules with hand-built positions.

Run from the project root:  python -m pytest tests/test_legal_moves.py -v
"""

import random

import pytest

from foursight.game import Game
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import (
    generate_all_legal_moves,
    generate_all_legal_moves_slow,
    generate_legal_and_pseudo_moves,
    generate_legal_moves,
    generate_legal_moves_slow,
)

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN

PIECE_CHOICES = [
    PieceType.PAWN, PieceType.PAWN,
    PieceType.KNIGHT, PieceType.BISHOP, PieceType.ROOK,
    PieceType.QUEEN, PieceType.DENOTED_QUEEN, PieceType.KING,
]


def make_game(placements):
    game = Game()
    for i, (color, ptype, square) in enumerate(placements):
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )
    return game


def key(move):
    captured = move.captured_piece.id if move.captured_piece else None
    return (move.from_square, move.to_square, move.promotion, captured)


def move_keys(moves):
    return sorted(key(m) for m in moves)


def targets(game, square):
    piece = game.board.piece_at(square)
    return sorted(m.to_square for m in generate_legal_moves(game, piece))


def playable(board):
    return [n for n, sq in board._squares.items() if sq.playable]


# ---------------------------------------------------------------
# Hand-built rules
# ---------------------------------------------------------------

def test_pinned_rook_may_move_along_the_pin_line_only():
    # Red king d5, red rook f5, blue rook k5: rank-5 pin.
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.ROOK, "f5"),
        (B, PieceType.ROOK, "k5"),
    ])
    t = targets(game, "f5")

    assert set(t) == {"e5", "g5", "h5", "i5", "j5", "k5"}   # incl. capture
    assert "f6" not in t and "f4" not in t


def test_pinned_knight_cannot_move():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.KNIGHT, "f5"),
        (B, PieceType.ROOK, "k5"),
    ])
    assert targets(game, "f5") == []


def test_diagonal_pin_restricts_bishop_to_the_diagonal():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.BISHOP, "f7"),
        (B, PieceType.BISHOP, "h9"),
    ])
    t = targets(game, "f7")

    assert set(t) == {"e6", "g8", "h9"}


def test_rook_pinned_diagonally_cannot_move():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.ROOK, "f7"),
        (B, PieceType.BISHOP, "h9"),
    ])
    assert targets(game, "f7") == []


def test_two_own_pieces_on_the_line_means_no_pin():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.KNIGHT, "f5"),
        (R, PieceType.KNIGHT, "h5"),
        (B, PieceType.ROOK, "k5"),
    ])
    assert len(targets(game, "f5")) > 0


def test_enemy_piece_between_means_no_pin():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.KNIGHT, "f5"),
        (Y, PieceType.KNIGHT, "h5"),
        (B, PieceType.ROOK, "k5"),
    ])
    assert len(targets(game, "f5")) > 0


def test_non_slider_behind_blocker_means_no_pin():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.KNIGHT, "f5"),
        (B, PieceType.KNIGHT, "k5"),
        (B, PieceType.PAWN, "g5"),
    ])
    assert len(targets(game, "f5")) > 0


def test_in_check_only_resolving_moves_are_legal():
    # Blue rook checks along rank 5; red rook can block or capture.
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.ROOK, "g8"),
        (B, PieceType.ROOK, "i5"),
    ])
    t = targets(game, "g8")

    assert set(t) == {"g5"}   # g5 blocks; i5 is not reachable from g8


def test_king_cannot_step_into_attack():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (B, PieceType.ROOK, "h6"),
    ])
    t = targets(game, "d5")

    assert "d6" not in t and "e6" not in t and "c6" not in t
    assert "d4" in t


def test_king_cannot_capture_a_defended_piece():
    game = make_game([
        (R, PieceType.KING, "d5"),
        (B, PieceType.KNIGHT, "e6"),
        (B, PieceType.ROOK, "e10"),     # defends e6
    ])
    assert "e6" not in targets(game, "d5")


def test_player_without_a_king_has_every_pseudo_legal_move():
    game = make_game([
        (R, PieceType.ROOK, "f5"),
        (B, PieceType.ROOK, "k5"),
    ])
    rook = game.board.piece_at("f5")

    assert move_keys(generate_legal_moves(game, rook)) == move_keys(
        generate_moves(game.board, rook)
    )


def test_pinned_pawn_pushing_off_the_line_is_illegal():
    # Red king d5, red pawn d6 (pushes up the d-file), blue rook d10:
    # the pawn is on the pin line, so pushing stays legal...
    game = make_game([
        (R, PieceType.KING, "d5"),
        (R, PieceType.PAWN, "d6"),
        (B, PieceType.ROOK, "d10"),
    ])
    assert "d7" in targets(game, "d6")

    # ...but a pawn pinned on a rank cannot push at all.
    game = make_game([
        (R, PieceType.KING, "d6"),
        (R, PieceType.PAWN, "f6"),
        (B, PieceType.ROOK, "k6"),
    ])
    assert targets(game, "f6") == []


# ---------------------------------------------------------------
# Equivalence with the original make/undo version
# ---------------------------------------------------------------

def random_game(rng, piece_count, king_chance=0.9):
    game = Game()
    squares = rng.sample(playable(game.board), piece_count)
    next_id = 0

    # Usually one king per color, so pins and checks actually occur.
    for color in Color:
        if squares and rng.random() < king_chance:
            game.board.add_piece(
                Piece(id=f"k{next_id}", color=color,
                      type=PieceType.KING, square=squares.pop())
            )
            next_id += 1

    for square in squares:
        game.board.add_piece(
            Piece(id=f"p{next_id}", color=rng.choice(list(Color)),
                  type=rng.choice(PIECE_CHOICES), square=square,
                  zombie=rng.random() < 0.12)
        )
        next_id += 1

    return game


def assert_same_legal_moves(game, label):
    for color in Color:
        fast = move_keys(generate_all_legal_moves(game, color))
        slow = move_keys(generate_all_legal_moves_slow(game, color))

        assert fast == slow, (
            f"{label}, {color.name}: "
            f"fast-only {sorted(set(fast) - set(slow))}, "
            f"slow-only {sorted(set(slow) - set(fast))}"
        )


def test_same_legal_moves_on_random_boards():
    rng = random.Random(31337)

    for n in range(120):
        game = random_game(rng, rng.randint(8, 45))
        assert_same_legal_moves(game, f"board {n}")


def test_same_legal_moves_on_crowded_boards():
    # Many pieces means many pins, checks and blocked lines.
    rng = random.Random(99)

    for n in range(25):
        game = random_game(rng, rng.randint(60, 90))
        assert_same_legal_moves(game, f"crowded board {n}")


def test_same_legal_moves_along_random_playouts():
    rng = random.Random(8)

    for run in range(2):
        game = Game()
        game.board.load_starting_position()

        for ply in range(70):
            assert_same_legal_moves(game, f"run {run} ply {ply}")

            candidates = [
                m
                for p in list(game.board.pieces_of_color(game.turn))
                for m in generate_moves(game.board, p)
            ]
            if candidates:
                game.make_move(rng.choice(candidates))
            game.next_turn()


def test_per_piece_function_matches_reference():
    rng = random.Random(2)

    for n in range(40):
        game = random_game(rng, rng.randint(10, 50))

        for piece in list(game.board.pieces()):
            fast = move_keys(generate_legal_moves(game, piece))
            slow = move_keys(generate_legal_moves_slow(game, piece))

            assert fast == slow, f"board {n}, {piece.id} on {piece.square}"


def test_generation_leaves_board_hash_and_history_untouched():
    rng = random.Random(4)

    for _ in range(20):
        game = random_game(rng, 40)
        pieces_before = {p.id: p.square for p in game.board.pieces()}
        hash_before = game.board.hash

        for color in Color:
            generate_all_legal_moves(game, color)

        assert game.history == []
        assert game.board.hash == hash_before
        assert {p.id: p.square for p in game.board.pieces()} == pieces_before


def test_legal_and_pseudo_pass_matches_the_separate_functions():
    rng = random.Random(61)

    for n in range(40):
        game = random_game(rng, rng.randint(10, 60))

        for color in Color:
            legal, pseudo = generate_legal_and_pseudo_moves(game, color)

            expected_pseudo = [
                m
                for piece in game.board.pieces_of_color(color)
                for m in generate_moves(game.board, piece)
            ]

            assert move_keys(legal) == move_keys(
                generate_all_legal_moves_slow(game, color)
            ), f"board {n} {color.name} legal"
            assert move_keys(pseudo) == move_keys(expected_pseudo), (
                f"board {n} {color.name} pseudo"
            )
