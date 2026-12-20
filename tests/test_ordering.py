"""
Tests for move ordering in foursight.search.

Run from the project root:  python -m pytest tests/test_ordering.py -v
"""

import random

import pytest

from foursight.game import Game
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import generate_all_legal_moves
from foursight.search import move_order_score, order_moves
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def game_from(placements, turn=R):
    game = Game()

    for i, spec in enumerate(placements):
        color, ptype, square = spec[:3]
        dead = len(spec) > 3 and spec[3]
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  zombie=dead)
        )

    game.turn = turn
    game.board.hash = compute_hash(game)
    return game


def move(game, a, b):
    for m in generate_all_legal_moves(game, game.turn):
        if (m.from_square, m.to_square) == (a, b):
            return m
    raise AssertionError(f"{a}-{b} not legal")


KINGS = [(R, P.KING, "e4"), (B, P.KING, "c9"),
         (Y, P.KING, "j12"), (G, P.KING, "k6")]


def capture_scores(victims):
    """Score of a red rook on d5 taking each victim type on a different file."""
    out = {}

    for i, victim in enumerate(victims):
        game = game_from(KINGS + [
            (R, P.ROOK, "d5"),
            (B, victim, "g5"),
        ])
        out[victim] = move_order_score(game, move(game, "d5", "g5"))

    return out


def test_captures_ordered_by_points():
    s = capture_scores([P.PAWN, P.KNIGHT, P.BISHOP, P.ROOK, P.QUEEN])

    assert s[P.PAWN] < s[P.KNIGHT] < s[P.BISHOP] == s[P.ROOK] < s[P.QUEEN]


def test_promoted_queen_is_a_decent_capture_not_a_pawn_capture():
    s = capture_scores([P.PAWN, P.KNIGHT, P.BISHOP, P.DENOTED_QUEEN])

    assert s[P.KNIGHT] < s[P.DENOTED_QUEEN] < s[P.BISHOP]
    assert s[P.DENOTED_QUEEN] > s[P.PAWN]


def test_capturing_a_dead_piece_ranks_like_a_quiet_move():
    game = game_from(KINGS + [
        (R, P.ROOK, "d5"),
        (B, P.QUEEN, "g5", True),
        (B, P.PAWN, "d9"),
    ])

    dead = move_order_score(game, move(game, "d5", "g5"))
    pawn = move_order_score(game, move(game, "d5", "d9"))

    assert dead < pawn
    assert dead <= 20


def test_lower_value_attacker_goes_first():
    # Two attackers on the same victim: a knight and a rook.
    game = game_from(KINGS + [
        (R, P.ROOK, "g2"),
        (R, P.KNIGHT, "f4"),
        (B, P.BISHOP, "g6"),
    ])
    knight = move(game, "f4", "g6")
    rook = move(game, "g2", "g6")

    assert move_order_score(game, knight) > move_order_score(game, rook)


def test_checks_rank_above_quiet_moves_only_when_thorough():
    game = game_from(KINGS + [(R, P.ROOK, "f4")])
    check = move(game, "f4", "f9")        # hmm: blue king on c9, rank 9
    quiet = move(game, "f4", "f5")

    assert move_order_score(game, check, thorough=True) > move_order_score(
        game, quiet, thorough=True
    )
    assert move_order_score(game, check) == move_order_score(game, quiet)


def test_double_check_ranks_above_single_check():
    # Rook to f8 checks blue (a8) and yellow (k8); to f9 only blue? use
    # the same geometry for both: f8 double, f10 none.
    single = game_from([
        (R, P.ROOK, "f4"), (R, P.KING, "e4"),
        (B, P.KING, "a8"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    double = game_from([
        (R, P.ROOK, "f4"), (R, P.KING, "e4"),
        (B, P.KING, "a8"), (Y, P.KING, "k8"), (G, P.KING, "k6"),
    ])

    one = move_order_score(single, move(single, "f4", "f8"), thorough=True)
    two = move_order_score(double, move(double, "f4", "f8"), thorough=True)

    # More than just two single checks added together.
    assert two > 2 * one > 0


def test_thorough_scoring_leaves_the_game_unchanged():
    game = game_from(KINGS + [(R, P.ROOK, "f4")])
    before = (game.board.hash, game.turn, len(game.history))

    for m in generate_all_legal_moves(game, R):
        move_order_score(game, m, thorough=True, safety=True)

    assert (game.board.hash, game.turn, len(game.history)) == before
    assert game.board.hash == compute_hash(game)


def random_position(seed, plies, shuffle=False):
    from foursight.movegen import generate_moves  # noqa: F401

    rng = random.Random(seed)
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)

    for _ in range(plies):
        moves = generate_all_legal_moves(game, game.turn)
        game.make_move(rng.choice(moves))
        game.next_turn()

    if shuffle:
        items = list(game.board._pieces.items())
        rng.shuffle(items)
        game.board._pieces.clear()
        game.board._pieces.update(items)

    return game


@pytest.mark.parametrize("thorough, safety",
                         [(False, False), (True, False), (True, True)])
def test_order_does_not_depend_on_piece_dict_order(thorough, safety):
    a = random_position(5, 24)
    b = random_position(5, 24, shuffle=True)

    assert list(a.board._pieces) != list(b.board._pieces)

    def keys(game):
        moves = generate_all_legal_moves(game, game.turn)
        order_moves(game, moves, thorough=thorough, safety=safety)
        return [(m.from_square, m.to_square, m.promotion) for m in moves]

    assert keys(a) == keys(b)
