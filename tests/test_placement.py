"""
Tests for capture points in Game and for foursight.placement.

Run from the project root:  python -m pytest tests/test_placement.py -v
"""

import math
import random

import pytest

from foursight.game import Game
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType
from foursight.placement import (
    PlacementParams,
    evaluate_placement,
    evaluate_terminal,
    expected_places,
    strengths_of,
)
from foursight.rules import generate_all_legal_moves, is_in_check
from foursight.search import search
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
ALL = (R, B, Y, G)
P = PieceType

KINGS = [(R, P.KING, "e4"), (B, P.KING, "c9"),
         (Y, P.KING, "j12"), (G, P.KING, "k6")]


def game_from(placements, turn=R, active=ALL):
    game = Game()

    for i, spec in enumerate(placements):
        color, ptype, square = spec[:3]
        dead = len(spec) > 3 and spec[3]
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  zombie=dead)
        )

    game.turn = turn
    game.active_players = list(active)
    game.board.hash = compute_hash(game)
    return game


def move(game, a, b):
    for m in generate_all_legal_moves(game, game.turn):
        if (m.from_square, m.to_square) == (a, b):
            return m
    raise AssertionError(f"{a}-{b} not legal")


# ---------------------------------------------------------------
# Points tracked by Game
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    "victim, expected",
    [(P.PAWN, 1), (P.KNIGHT, 3), (P.BISHOP, 5), (P.ROOK, 5),
     (P.QUEEN, 9), (P.DENOTED_QUEEN, 1)],
)
def test_capture_points_are_counted_and_undone(victim, expected):
    game = game_from(KINGS + [(R, P.ROOK, "d5"), (B, victim, "g5")])

    game.make_move(move(game, "d5", "g5"))

    assert game.points[R] == expected
    assert sum(game.points.values()) == expected

    game.undo_move()

    assert all(v == 0 for v in game.points.values())


def test_dead_pieces_score_nothing_in_the_game_counter():
    game = game_from(KINGS + [(R, P.ROOK, "d5"), (B, P.QUEEN, "g5", True)])

    game.make_move(move(game, "d5", "g5"))

    assert game.points[R] == 0


def test_en_passant_capture_counts_the_pawn():
    game = game_from(KINGS + [(R, P.PAWN, "d2"), (B, P.PAWN, "c4")])

    game.make_move(move(game, "d2", "d4"))
    game.next_turn()
    capture = next(m for m in generate_all_legal_moves(game, B)
                   if m.is_en_passant)
    game.make_move(capture)

    assert game.points[B] == 1

    game.undo_move()

    assert game.points[B] == 0


def test_points_survive_a_random_playout_and_full_undo():
    rng = random.Random(3)
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)
    expected = {c: 0 for c in ALL}

    for _ in range(150):
        moves = generate_all_legal_moves(game, game.turn)
        m = rng.choice(moves)
        victim = m.captured_piece

        if victim is not None:
            expected[game.turn] += game.capture_points[victim.type]

        game.make_move(m)
        game.next_turn()

        assert game.points == expected

    while game.history:
        game.undo_move()

    assert all(v == 0 for v in game.points.values())


# ---------------------------------------------------------------
# The model
# ---------------------------------------------------------------

def test_expected_places_always_add_up_to_ten():
    rng = random.Random(1)

    for _ in range(50):
        strengths = {c: rng.uniform(-40, 120) for c in ALL}

        assert math.isclose(
            sum(expected_places(strengths, 10.0).values()), 10.0
        )


def test_equal_strengths_give_equal_places():
    places = expected_places({c: 7.0 for c in ALL}, 10.0)

    assert all(math.isclose(v, 2.5) for v in places.values())


def test_more_strength_means_a_better_place():
    places = expected_places({R: 30, B: 20, Y: 10, G: 0}, 10.0)

    assert places[R] < places[B] < places[Y] < places[G]


def test_a_huge_lead_means_place_one_and_a_huge_deficit_place_four():
    places = expected_places({R: 1000, B: 0, Y: 0, G: -1000}, 10.0)

    assert math.isclose(places[R], 1.0, abs_tol=1e-6)
    assert math.isclose(places[G], 4.0, abs_tol=1e-6)


def test_temperature_scales_the_sensitivity():
    strengths = {R: 10, B: 0, Y: 0, G: 0}
    sharp = expected_places(strengths, 2.0)[R]
    blunt = expected_places(strengths, 40.0)[R]

    assert sharp < blunt < 2.5


def test_symmetric_start_is_even_for_all_players():
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)

    totals = {c: a.total() for c, a in evaluate_placement(game).players.items()}

    assert max(totals.values()) - min(totals.values()) < 1e-9
    assert math.isclose(-totals[R], 2.5)


def test_scoring_a_point_improves_the_scorer_and_hurts_the_others():
    game = game_from(KINGS + [(R, P.ROOK, "d5")])
    before = evaluate_placement(game).players

    game.points[R] += 5
    after = evaluate_placement(game).players

    assert after[R].total() > before[R].total()
    for other in (B, Y, G):
        assert after[other].total() < before[other].total()


def test_material_counts_but_dead_pieces_and_eliminated_players_do_not():
    params = PlacementParams(mating_weight=0.0, material_weight=1.0, development_weight=0.0,
                             check_penalty=0.0)
    game = game_from(KINGS + [
        (R, P.QUEEN, "d5"), (B, P.QUEEN, "g5", True)    # blue's is dead
    ])

    s = strengths_of(game, params)

    assert s[R] == 9.0 and s[B] == 0.0

    # A live queen of a player who is no longer in the game: no strength.
    game = game_from(
        [k for k in KINGS if k[0] is not B]
        + [(R, P.QUEEN, "d5"), (B, P.QUEEN, "g5")],
        active=(R, Y, G),
    )

    assert strengths_of(game, params)[B] == 0.0


def test_promoted_queen_counts_as_a_queen_for_material():
    params = PlacementParams(mating_weight=0.0, material_weight=1.0, development_weight=0.0,
                             check_penalty=0.0)
    game = game_from(KINGS + [(R, P.DENOTED_QUEEN, "d5")])

    assert strengths_of(game, params)[R] == 9.0


def test_being_in_check_costs_strength():
    params = PlacementParams(mating_weight=0.0, material_weight=0.0, development_weight=0.0,
                             check_penalty=2.0)
    game = game_from([
        (R, P.KING, "e4"), (B, P.KING, "c9"), (Y, P.KING, "j12"),
        (G, P.KING, "k6"), (B, P.ROOK, "e9"),
    ])

    assert strengths_of(game, params)[R] == -2.0
    assert strengths_of(game, params)[B] == 0.0


def test_developed_minor_pieces_add_strength():
    params = PlacementParams(mating_weight=0.0, material_weight=0.0, development_weight=1.0,
                             check_penalty=0.0)
    game = game_from(KINGS + [
        (R, P.KNIGHT, "e1"),          # home
        (R, P.KNIGHT, "f3"),          # developed
        (R, P.BISHOP, "i1"),          # home
    ])

    assert strengths_of(game, params)[R] == 1.0


# ---------------------------------------------------------------
# Terminal positions
# ---------------------------------------------------------------

MATE_POSITION = [
    (B, P.KING, "a8"), (R, P.QUEEN, "c8"), (R, P.ROOK, "a4"),
    (R, P.ROOK, "a11"), (R, P.KING, "e4"),
    (Y, P.KING, "j12"), (G, P.KING, "k6"),
]

STALEMATE_POSITION = [
    (B, P.KING, "a8"), (R, P.QUEEN, "c7"), (R, P.ROOK, "b11"),
    (R, P.KING, "e4"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
]


def test_terminal_checkmate_credits_the_player_who_moved_last():
    game = game_from(MATE_POSITION, turn=R)
    # Red just moved (a queen shuffle), so blue is to move and mated.
    game.make_move(move(game, "e4", "e5"))
    game.next_turn()

    assert game.turn is B and not generate_all_legal_moves(game, B)

    result = evaluate_terminal(game)

    assert result.players[R].points == 20
    assert result.players[R].total() > evaluate_placement(game).players[R].total()


def test_terminal_stalemate_gives_the_stalemated_player_the_points():
    game = game_from(STALEMATE_POSITION, turn=R)
    game.make_move(move(game, "e4", "e5"))
    game.next_turn()

    assert game.turn is B and not generate_all_legal_moves(game, B)

    result = evaluate_terminal(game)

    assert result.players[B].points == 20


# ---------------------------------------------------------------
# In the search
# ---------------------------------------------------------------

def pick(game, depth):
    """Root search like best_move, but `depth` plies (kept small for speed)."""
    me = game.turn
    best, best_total = None, float("-inf")

    for m in generate_all_legal_moves(game, me):
        game.make_move(m)
        game.next_turn()
        total = search(game, depth - 1).players[me].total()
        game.undo_move()

        if total > best_total:
            best, best_total = m, total

    return best


def placement_game(placements, turn=R):
    game = game_from(placements, turn)
    game.evaluator = "placement"
    return game


def test_search_with_placement_takes_a_free_queen():
    game = placement_game(KINGS + [(R, P.ROOK, "d5"), (B, P.QUEEN, "g5")])

    chosen = pick(game, 2)

    assert (chosen.from_square, chosen.to_square) == ("d5", "g5")


def test_search_with_placement_declines_a_poisoned_pawn():
    # Taking the pawn on g5 loses the rook to the blue bishop's capture
    # (5 points to blue for 1 point gained).
    game = placement_game(KINGS + [
        (R, P.ROOK, "d5"), (B, P.PAWN, "g5"),
        (B, P.BISHOP, "i7"),
    ])
    game.active_players = [R, B]
    game.board.hash = compute_hash(game)

    chosen = pick(game, 2)

    assert (chosen.from_square, chosen.to_square) != ("d5", "g5")


def test_search_with_placement_goes_for_mate():
    # Blue's king on a8 is already in check from the rooks on a4 and
    # a11; Red's queen on c4 can take away the last squares.
    game = placement_game([
        (B, P.KING, "a8"), (R, P.QUEEN, "c4"), (R, P.ROOK, "a4"),
        (R, P.ROOK, "a11"), (R, P.KING, "e4"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ], turn=R)

    chosen = pick(game, 2)

    game.make_move(chosen)
    game.next_turn()

    assert is_in_check(game.board, B)
    assert not generate_all_legal_moves(game, B)


def test_points_are_part_of_the_table_key_in_placement_mode():
    game = placement_game(KINGS + [(R, P.ROOK, "d5")])

    search(game, 1)
    keys = list(game.tt.table)

    assert keys and all(isinstance(k, tuple) for k in keys)


def test_classic_evaluator_is_still_the_default():
    game = game_from(KINGS + [(R, P.ROOK, "d5")])

    assert game.evaluator == "classic"

    search(game, 1)

    assert all(isinstance(k, int) for k in game.tt.table)
