"""
Incremental hash tests for Game.make_move / next_turn / undo_move.

The invariant under test: after any sequence of make_move, next_turn and
undo_move, board.hash equals what compute_hash(game) would give from
scratch, and undoing everything returns the hash to its starting value.

compute_hash includes the side-to-move key but board.hash starts without
it, so each test resyncs once at the start with `sync(game)`.

Run from the project root:  python -m pytest tests/test_game_hash.py -v
"""

import random

from foursight.game import Game
from foursight.move import Move
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


def sync(game):
    game.board.hash = compute_hash(game)


def game_with(placements):
    game = Game()
    for i, (color, ptype, square) in enumerate(placements):
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )
    sync(game)
    return game


def test_plain_move_round_trip():
    game = game_with([(R, PieceType.ROOK, "d5")])
    h0 = game.board.hash
    rook = game.board.piece_at("d5")

    game.make_move(Move("d5", "d9", rook))
    assert game.board.hash == compute_hash(game)

    game.undo_move()
    assert game.board.hash == h0


def test_capture_round_trip():
    game = game_with([
        (R, PieceType.ROOK, "d5"),
        (B, PieceType.KNIGHT, "g5"),
    ])
    h0 = game.board.hash
    rook = game.board.piece_at("d5")
    knight = game.board.piece_at("g5")

    game.make_move(Move("d5", "g5", rook, captured_piece=knight))
    assert game.board.hash == compute_hash(game)

    game.undo_move()
    assert game.board.hash == h0
    assert game.board.piece_at("g5") is knight


def test_promotion_round_trip():
    game = game_with([(R, PieceType.PAWN, "e7")])
    h0 = game.board.hash
    pawn = game.board.piece_at("e7")

    game.make_move(
        Move("e7", "e8", pawn, promotion=PieceType.DENOTED_QUEEN)
    )
    assert pawn.type == PieceType.DENOTED_QUEEN
    assert game.board.hash == compute_hash(game)

    game.undo_move()
    assert pawn.type == PieceType.PAWN and pawn.promoted is False
    assert game.board.hash == h0
    assert game.board.hash == compute_hash(game)


def test_promotion_with_capture_round_trip():
    game = game_with([
        (R, PieceType.PAWN, "e7"),
        (B, PieceType.KNIGHT, "f8"),
    ])
    h0 = game.board.hash
    pawn = game.board.piece_at("e7")
    knight = game.board.piece_at("f8")

    game.make_move(
        Move(
            "e7", "f8", pawn,
            captured_piece=knight,
            promotion=PieceType.DENOTED_QUEEN,
        )
    )
    assert game.board.hash == compute_hash(game)

    game.undo_move()
    assert game.board.hash == h0
    assert game.board.hash == compute_hash(game)


def test_next_turn_keeps_hash_in_sync():
    game = game_with([(R, PieceType.ROOK, "d5")])

    game.next_turn()

    assert game.turn == B
    assert game.board.hash == compute_hash(game)


def test_make_next_undo_round_trip_restores_hash_and_turn():
    """The exact pattern search.py uses."""
    game = game_with([(R, PieceType.ROOK, "d5")])
    h0 = game.board.hash
    rook = game.board.piece_at("d5")

    game.make_move(Move("d5", "d9", rook))
    game.next_turn()
    game.undo_move()

    assert game.turn == R
    assert game.board.hash == h0
    assert game.board.hash == compute_hash(game)


def test_random_playout_then_full_undo():
    rng = random.Random(7)
    game = Game()
    game.board.load_starting_position()
    sync(game)

    hashes = [game.board.hash]

    for _ in range(120):
        candidates = [
            m
            for p in list(game.board.pieces_of_color(game.turn))
            for m in generate_moves(game.board, p)
        ]
        if not candidates:
            game.next_turn()
            continue

        game.make_move(rng.choice(candidates))
        game.next_turn()

        assert game.board.hash == compute_hash(game)
        hashes.append(game.board.hash)

    while game.history:
        hashes.pop()
        game.undo_move()
        assert game.board.hash == hashes[-1]
        assert game.board.hash == compute_hash(game)


def test_next_turn_skips_eliminated_players():
    game = game_with([(R, PieceType.ROOK, "d5")])
    game.active_players = [R, G]

    game.next_turn()

    assert game.turn == G
    assert game.board.hash == compute_hash(game)

    game.next_turn()

    assert game.turn == R
    assert game.board.hash == compute_hash(game)


def test_next_turn_with_one_player_left_stays_put():
    game = game_with([(R, PieceType.ROOK, "d5")])
    game.active_players = [R]

    game.next_turn()

    assert game.turn == R
    assert game.board.hash == compute_hash(game)
