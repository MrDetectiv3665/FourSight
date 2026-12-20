"""
Tests for castling and en passant.

Run from the project root:  python -m pytest tests/test_castling_ep.py -v
"""

import random

import pytest

from foursight.castling import CASTLING
from foursight.game import Game
from foursight.match import Match
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import (
    generate_all_legal_moves,
    generate_all_legal_moves_slow,
    is_in_check,
)
from foursight.scoring import ScoringRules
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType
ALL = (R, B, Y, G)


def game_from(placements, turn=R, active=ALL):
    game = Game()

    for i, spec in enumerate(placements):
        color, ptype, square = spec[:3]
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  has_moved=len(spec) > 3 and spec[3])
        )

    game.turn = turn
    game.active_players = list(active)
    game.board.hash = compute_hash(game)
    return game


def moves_of(game, color=None):
    return generate_all_legal_moves(game, color or game.turn)


def find(game, a, b, color=None):
    for m in moves_of(game, color):
        if (m.from_square, m.to_square) == (a, b):
            return m
    return None


def step(game, a, b):
    move = find(game, a, b)
    assert move is not None, f"{a}-{b} is not legal"
    game.make_move(move)
    game.next_turn()
    return move


# Where the other three kings go while one color's castling is tested.
SAFE_KINGS = {
    R: "e4", B: "c9", Y: "j12", G: "k6",
}
HOMES = {c: CASTLING[c][0][0] for c in ALL}


def castle_position(color, rooks=(True, True), extra=()):
    """`color` on its home squares with the chosen rooks, nothing between."""
    pieces = [(color, P.KING, HOMES[color])]

    for (king_home, rook_home, *_), present in zip(CASTLING[color], rooks):
        if present:
            pieces.append((color, P.ROOK, rook_home))

    for other in ALL:
        if other is not color:
            pieces.append((other, P.KING, SAFE_KINGS[other]))

    return game_from(pieces + list(extra), turn=color)


CASES = [
    (color, index)
    for color in ALL
    for index in (0, 1)
]


# ---------------------------------------------------------------
# Castling
# ---------------------------------------------------------------

@pytest.mark.parametrize("color, index", CASES)
def test_castling_moves_king_two_squares_and_rook_next_to_it(color, index):
    king_home, rook_home, king_to, rook_to, name = CASTLING[color][index]
    game = castle_position(color)

    move = find(game, king_home, king_to)

    assert move is not None and move.is_castle
    assert move.rook_to == rook_to

    game.make_move(move)

    assert game.board.piece_at(king_to).type is P.KING
    assert game.board.piece_at(rook_to).type is P.ROOK
    assert game.board.piece_at(king_home) is None
    assert game.board.piece_at(rook_home) is None
    assert game.board.hash == compute_hash(game)

    game.undo_move()

    assert game.board.piece_at(king_home).type is P.KING
    assert game.board.piece_at(rook_home).type is P.ROOK
    assert not game.board.piece_at(king_home).has_moved
    assert not game.board.piece_at(rook_home).has_moved
    assert game.board.hash == compute_hash(game)


def test_short_side_is_three_squares_and_long_side_four():
    # The names come from the distance to the rook.
    for color in ALL:
        (kh, rh1, *_r1, name1), (_kh2, rh2, *_r2, name2) = CASTLING[color]

        d1 = max(abs(ord(kh[0]) - ord(rh1[0])), abs(int(kh[1:]) - int(rh1[1:])))
        d2 = max(abs(ord(kh[0]) - ord(rh2[0])), abs(int(kh[1:]) - int(rh2[1:])))

        assert (d1, name1) == (3, "O-O")
        assert (d2, name2) == (4, "O-O-O")


@pytest.mark.parametrize("color", ALL)
def test_one_rook_missing_means_one_castle(color):
    game = castle_position(color, rooks=(True, False))

    castles = [m for m in moves_of(game) if m.is_castle]

    assert len(castles) == 1 and castles[0].to_square == CASTLING[color][0][2]


def test_king_that_has_moved_cannot_castle():
    game = game_from([
        (R, P.KING, "h1", True), (R, P.ROOK, "k1"),
        (B, P.KING, "c9"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    assert not any(m.is_castle for m in moves_of(game))


def test_rook_that_has_moved_cannot_castle():
    game = game_from([
        (R, P.KING, "h1"), (R, P.ROOK, "k1", True),
        (B, P.KING, "c9"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    assert not any(m.is_castle for m in moves_of(game))


def test_rook_that_left_and_came_back_cannot_castle():
    game = castle_position(R, rooks=(True, False))

    step(game, "k1", "k2")
    game.turn = R
    game.board.hash = compute_hash(game)
    step(game, "k2", "k1")
    game.turn = R
    game.board.hash = compute_hash(game)

    assert not any(m.is_castle for m in moves_of(game))


def test_piece_between_blocks_castling():
    for square in ("i1", "j1"):
        game = castle_position(R, rooks=(True, False),
                               extra=[(R, P.KNIGHT, square)])
        assert not any(m.is_castle for m in moves_of(game)), square

    # long side: the square next to the rook matters too
    for square in ("e1", "f1", "g1"):
        game = castle_position(R, rooks=(False, True),
                               extra=[(R, P.BISHOP, square)])
        assert not any(m.is_castle for m in moves_of(game)), square


def test_cannot_castle_out_of_check():
    game = castle_position(R, extra=[(B, P.ROOK, "h8")])

    assert is_in_check(game.board, R)
    assert not any(m.is_castle for m in moves_of(game))


def test_cannot_castle_across_or_onto_an_attacked_square():
    # short side: king crosses i1 and lands on j1
    for file in ("i", "j"):
        game = castle_position(R, rooks=(True, False),
                               extra=[(B, P.ROOK, f"{file}8")])
        assert not any(m.is_castle for m in moves_of(game)), file

    # long side: king crosses g1 and lands on f1
    for file in ("g", "f"):
        game = castle_position(R, rooks=(False, True),
                               extra=[(B, P.ROOK, f"{file}8")])
        assert not any(m.is_castle for m in moves_of(game)), file


def test_attacked_rook_or_far_square_does_not_stop_castling():
    short = castle_position(R, rooks=(True, False),
                            extra=[(B, P.ROOK, "k8")])
    long = castle_position(R, rooks=(False, True),
                           extra=[(B, P.ROOK, "d8"), (B, P.ROOK, "e9")])

    assert any(m.is_castle for m in moves_of(short))
    assert any(m.is_castle for m in moves_of(long))


def test_attacks_by_dead_pieces_do_not_stop_castling():
    game = castle_position(R, rooks=(True, False))
    game.board.add_piece(
        Piece(id="dead", color=B, type=P.ROOK, square="j8", zombie=True)
    )

    assert any(m.is_castle for m in moves_of(game))


def test_castling_right_is_part_of_the_hash():
    with_right = castle_position(R, rooks=(True, False))
    without = castle_position(R, rooks=(True, False))
    without.board.piece_at("k1").has_moved = True
    without.board.hash = compute_hash(without)

    assert compute_hash(with_right) != compute_hash(without)


def test_castling_notation_in_a_match():
    for color in ALL:
        for index in (0, 1):
            game = castle_position(color)
            match = Match(game, ScoringRules(insufficient_material_draw=False))
            name = CASTLING[color][index][4]

            move = next(
                m for m in match.legal_moves()
                if m.is_castle and m.to_square == CASTLING[color][index][2]
            )
            match.play(move)

            # a "+" follows if the castled rook happens to give check
            assert match.notation[0][0] == color
            assert match.notation[0][1].rstrip("+") == name


# ---------------------------------------------------------------
# En passant
# ---------------------------------------------------------------

def ep_position(extra, turn=R):
    pieces = [
        (R, P.KING, "e4"), (B, P.KING, "c9"),
        (Y, P.KING, "j12"), (G, P.KING, "m6"),
    ]
    return game_from(pieces + extra, turn=turn)


def test_double_step_creates_the_right_and_capture_works():
    game = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])

    step(game, "d2", "d4")

    assert game.board.ep_targets[R] == ("d3", "d4")

    capture = find(game, "c4", "d3")

    assert capture is not None and capture.is_en_passant
    assert capture.captured_piece.square == "d4"

    before = game.board.hash
    game.make_move(capture)

    assert game.board.piece_at("d4") is None
    assert game.board.piece_at("d3").color is B
    assert game.board.hash == compute_hash(game)

    game.undo_move()

    assert game.board.piece_at("d4").color is R
    assert game.board.piece_at("c4").color is B
    assert game.board.piece_at("d3") is None
    assert game.board.hash == before == compute_hash(game)


def test_no_right_after_a_single_step_or_for_the_owner():
    game = ep_position([(R, P.PAWN, "d3"), (B, P.PAWN, "c4")])

    step(game, "d3", "d4")

    assert R not in game.board.ep_targets
    assert find(game, "c4", "d3") is None


def test_right_lasts_until_the_owner_moves_again():
    # Blue and yellow move first; green can still take on its turn.
    game = ep_position([
        (R, P.PAWN, "k2"), (G, P.PAWN, "l4"),
        (B, P.PAWN, "b5"), (Y, P.PAWN, "e12"),
    ])

    step(game, "k2", "k4")
    step(game, "b5", "c5")
    step(game, "e12", "e11")

    capture = find(game, "l4", "k3")

    assert capture is not None and capture.is_en_passant

    # Once red moves again, the right is gone.
    game.turn = R
    game.board.hash = compute_hash(game)
    step(game, "e4", "e5")

    assert R not in game.board.ep_targets
    assert find(game, "l4", "k3", G) is None


@pytest.mark.parametrize(
    "capturer_color, capturer_square",
    [(B, "f4"), (G, "h4")],
)
def test_centre_pawns_can_be_taken_from_either_side(
    capturer_color, capturer_square
):
    game = ep_position([
        (R, P.PAWN, "g2"), (capturer_color, P.PAWN, capturer_square),
    ])

    step(game, "g2", "g4")

    assert find(game, capturer_square, "g3", capturer_color).is_en_passant


def test_pawn_on_the_wrong_side_cannot_take():
    game = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c5")])

    step(game, "d2", "d4")

    assert find(game, "c5", "d3") is None


def test_en_passant_that_exposes_the_king_is_illegal():
    # Blue king a4, blue pawn c4, red pawn lands on d4, red rook h4:
    # taking en passant removes both pawns and opens the rank.
    game = game_from([
        (R, P.KING, "e1"), (R, P.PAWN, "d2"), (R, P.ROOK, "h4"),
        (B, P.KING, "a4"), (B, P.PAWN, "c4"),
        (Y, P.KING, "j12"), (G, P.KING, "m10"),
    ])

    step(game, "d2", "d4")

    assert not is_in_check(game.board, B)
    assert find(game, "c4", "d3") is None


def test_en_passant_scores_one_point_and_is_recorded():
    game = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])
    match = Match(game, ScoringRules(insufficient_material_draw=False))

    match.play(next(m for m in match.legal_moves()
                    if (m.from_square, m.to_square) == ("d2", "d4")))
    capture = next(m for m in match.legal_moves() if m.is_en_passant)
    match.play(capture)

    assert match.points[B] == 1
    assert match.notation[0] == (R, "d2-d4")
    assert match.notation[1][0] == B
    assert match.notation[1][1].rstrip("+") == "c4xd3"


def test_en_passant_right_ends_when_its_owner_is_eliminated():
    game = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])
    match = Match(game, ScoringRules(insufficient_material_draw=False))

    match.play(next(m for m in match.legal_moves()
                    if (m.from_square, m.to_square) == ("d2", "d4")))
    match.resign(R)

    assert R not in game.board.ep_targets
    assert game.board.hash == compute_hash(game)
    assert not any(m.is_en_passant for m in match.legal_moves())


def test_dead_pawn_cannot_be_taken_en_passant():
    game = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])

    step(game, "d2", "d4")
    game.board.piece_at("d4").zombie = True

    assert find(game, "c4", "d3") is None


def test_en_passant_right_is_part_of_the_hash():
    a = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])
    b = ep_position([(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])

    step(a, "d2", "d4")                 # right exists
    b.board.move_piece("d2", "d4")      # same pieces, no right
    b.next_turn()

    assert a.board.piece_at("d4") and b.board.piece_at("d4")
    assert compute_hash(a) != compute_hash(b)


# ---------------------------------------------------------------
# Random play with castling and en passant available
# ---------------------------------------------------------------

def rich_start():
    """Standard start with knights, bishops and queens removed, so every
    color can castle both ways and pawns are free to meet each other."""
    game = Game()
    game.board.load_starting_position()

    for piece in list(game.board.pieces()):
        if piece.type in (P.KNIGHT, P.BISHOP, P.QUEEN):
            game.board.remove_piece(piece.square)

    game.board.hash = compute_hash(game)
    return game


def signature(move):
    return (move.from_square, move.to_square, str(move.promotion),
            move.is_castle, move.is_en_passant)


def test_random_playouts_keep_hash_and_undo_exact_and_match_slow_generation():
    seen = {"castle": 0, "ep": 0}

    for seed in range(12):
        rng = random.Random(seed)
        game = rich_start()
        start = compute_hash(game)
        hashes = [game.board.hash]
        snapshots = []

        for _ in range(140):
            fast = generate_all_legal_moves(game, game.turn)
            slow = generate_all_legal_moves_slow(game, game.turn)

            assert sorted(map(signature, fast)) == sorted(map(signature, slow))

            if not fast:
                break

            # Random play almost never reaches these by itself, so lean
            # toward them (and toward pawn moves, which create the rights).
            special = [m for m in fast if m.is_castle or m.is_en_passant]
            pawns = [m for m in fast if m.piece.type is P.PAWN]

            if special and rng.random() < 0.8:
                move = rng.choice(special)
            elif pawns and rng.random() < 0.7:
                move = rng.choice(pawns)
            else:
                move = rng.choice(fast)

            seen["castle"] += move.is_castle
            seen["ep"] += move.is_en_passant

            game.make_move(move)
            game.next_turn()

            assert game.board.hash == compute_hash(game)
            hashes.append(game.board.hash)

        while game.history:
            hashes.pop()
            game.undo_move()
            assert game.board.hash == hashes[-1] == compute_hash(game)

        assert game.board.hash == start
        assert not game.board.ep_targets

    # the test would be vacuous if no castle or en passant ever happened
    assert seen["castle"] > 0
    assert seen["ep"] > 0


def test_full_random_games_with_a_match_run_to_the_end():
    from foursight.arena import RandomPlayer, play_game

    total_castles = 0

    for seed in range(6):
        players = {c: RandomPlayer(seed * 4 + i) for i, c in enumerate(ALL)}
        outcome = play_game(players, None, max_plies=300,
                            game=rich_start())
        total_castles += sum(
            1 for _, text in outcome.match.notation if text.startswith("O-O")
        )

        assert outcome.result is not None

    assert total_castles > 0


def test_king_that_moved_and_came_back_cannot_castle():
    game = castle_position(R)
    king = game.board.piece_at("h1")

    assert any(m.is_castle for m in moves_of(game))

    king.has_moved = True
    game.board.hash = compute_hash(game)

    assert not any(m.is_castle for m in moves_of(game))


def test_a_player_cannot_take_their_own_pawn_en_passant():
    # The red pawn on e2 attacks d3, the square the d-pawn just crossed.
    game = ep_position([(R, P.PAWN, "d2"), (R, P.PAWN, "e2")])

    step(game, "d2", "d4")

    game.turn = R                   # the other players have moved on
    game.board.hash = compute_hash(game)

    assert game.board.ep_targets[R] == ("d3", "d4")
    assert not any(m.is_en_passant for m in moves_of(game, R))


# ---------------------------------------------------------------
# Two chess.com experiments (2026-12-06)
# ---------------------------------------------------------------

def _native_legal(game, color):
    from foursight import native

    if not native.available():
        return None

    return native.legal_moves(game, color)[0]


@pytest.mark.parametrize("capturer", ["b7", "d7"])
def test_en_passant_onto_c8_promotes_from_either_side_of_the_pawn(capturer):
    # A Blue pawn b8-d8 skips c8; a Red pawn on b7 or d7 takes on c8, which
    # is Red's promotion rank, so the capture also promotes. (A pawn on b7
    # is "behind" the pushed pawn and still takes it: chess.com allows it.)
    game = ep_position([(B, P.PAWN, "b8"), (R, P.PAWN, capturer, True)],
                       turn=B)

    step(game, "b8", "d8")
    game.turn = R
    game.board.hash = compute_hash(game)

    capture = find(game, capturer, "c8")

    assert capture is not None and capture.is_en_passant
    assert capture.captured_piece.square == "d8"
    assert capture.promotion is P.DENOTED_QUEEN

    native_set = _native_legal(game, R)

    if native_set is not None:
        assert (capturer, "c8", True, False, True) in native_set

    before = game.board.hash
    game.make_move(capture)

    queen = game.board.piece_at("c8")

    assert queen.color is R and queen.type is P.DENOTED_QUEEN and queen.promoted
    assert game.board.piece_at("d8") is None
    assert game.board.hash == compute_hash(game)

    game.undo_move()

    assert game.board.piece_at(capturer).type is P.PAWN
    assert game.board.piece_at("d8").color is B
    assert game.board.hash == before == compute_hash(game)


def test_piece_on_the_skipped_square_is_taken_alone():
    # Red pawn d3; Blue pawn b4-d4 skips c4; a Green bishop then lands on c4.
    # The capture d3xc4 is an ordinary capture of the bishop: the Blue pawn
    # on d4 stays (chess.com; Tetrarch's RULES.md assumption 8 is wrong).
    game = ep_position([(B, P.PAWN, "b4"), (R, P.PAWN, "d3", True)], turn=B)

    step(game, "b4", "d4")
    game.board.add_piece(Piece(id="gb", color=G, type=P.BISHOP, square="c4"))
    game.turn = R
    game.board.hash = compute_hash(game)

    capture = find(game, "d3", "c4")

    assert capture is not None and not capture.is_en_passant
    assert capture.captured_piece.color is G

    native_set = _native_legal(game, R)

    if native_set is not None:
        assert ("d3", "c4", False, False, False) in native_set
        assert ("d3", "c4", False, False, True) not in native_set

    game.make_move(capture)

    assert game.board.piece_at("c4").color is R
    assert game.board.piece_at("d4").color is B and \
        game.board.piece_at("d4").type is P.PAWN
