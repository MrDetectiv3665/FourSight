"""
Smoke tests for foursight.evaluation.

Run from the project root:  python -m pytest tests/test_evaluation.py -v

These check that the evaluator runs and that the symmetric starting
position evaluates identically for all four players. They do not judge
whether any weight is good.
"""

import random
from dataclasses import fields

from foursight.evaluation import (
    PlayerAssessment,
    PositionEvaluation,
    evaluate_all_players,
    evaluate_center_control,
    evaluate_material,
    evaluate_player,
    evaluate_tactics,
)
from foursight.game import Game
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType


def start_game():
    game = Game()
    game.board.load_starting_position()
    return game


def played_game(plies, seed):
    """Starting position followed by `plies` random pseudo-legal moves."""
    rng = random.Random(seed)
    game = start_game()

    for _ in range(plies):
        candidates = [
            m
            for p in list(game.board.pieces_of_color(game.turn))
            for m in generate_moves(game.board, p)
        ]
        if candidates:
            game.make_move(rng.choice(candidates))
        game.next_turn()

    return game


def test_shared_context_matches_independent_computation():
    """
    evaluate_all_players shares legal moves and pins across all
    features. evaluate_player with no context computes everything
    independently, the original way. Both must agree on every field.
    """
    for seed, plies in [(1, 0), (1, 13), (2, 24), (3, 37), (4, 50)]:
        game = played_game(plies, seed)

        shared = evaluate_all_players(game).players

        for color in game.active_players:
            independent = evaluate_player(game, color)

            for f in fields(PlayerAssessment):
                assert (
                    getattr(shared[color], f.name)
                    == getattr(independent, f.name)
                ), f"seed={seed} plies={plies} {color.name} {f.name}"


def test_evaluate_all_players_returns_one_assessment_per_player():
    game = start_game()

    result = evaluate_all_players(game)

    assert isinstance(result, PositionEvaluation)
    assert set(result.players) == set(Color)
    for assessment in result.players.values():
        assert isinstance(assessment, PlayerAssessment)
        assert isinstance(assessment.total(), (int, float))


def test_starting_position_is_symmetric():
    game = start_game()
    players = evaluate_all_players(game).players

    for field in ("material", "development", "mobility", "king_safety",
                  "center_control", "initiative", "tactics"):
        values = {getattr(players[c], field) for c in Color}
        assert len(values) == 1, f"{field} differs between players: {values}"

    assert len({players[c].total() for c in Color}) == 1


def test_material_counts_only_own_pieces():
    game = Game()
    game.board.add_piece(
        Piece(id="r", color=Color.RED, type=PieceType.ROOK, square="d5")
    )
    game.board.add_piece(
        Piece(id="n", color=Color.BLUE, type=PieceType.KNIGHT, square="g5")
    )

    assert evaluate_material(game, Color.RED) == 500
    assert evaluate_material(game, Color.BLUE) == 300


def test_starting_material_value():
    # 8 pawns + 2 knights + 2 bishops + 2 rooks + queen + king (0)
    game = start_game()

    assert evaluate_material(game, Color.RED) == 800 + 600 + 1000 + 1000 + 900


def test_tactics_term_is_zero_in_starting_position():
    game = start_game()

    for color in Color:
        assert evaluate_tactics(game, color) == 0


def test_center_control_counts_pseudo_legal_moves_not_legal_ones():
    """
    The red knight on f5 is pinned to the red king on d5 by a blue rook
    on k5, so it has no legal moves. Its jump to g7 (a center square)
    is still a pseudo-legal move, and center control has always counted
    those. Both code paths must give 15, not 0.
    """
    game = Game()
    for i, (color, ptype, square) in enumerate([
        (Color.RED, PieceType.KING, "d5"),
        (Color.RED, PieceType.KNIGHT, "f5"),
        (Color.BLUE, PieceType.ROOK, "k5"),
        (Color.BLUE, PieceType.KING, "k9"),
    ]):
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )

    assert evaluate_center_control(game, Color.RED) == 15            # no ctx
    assert evaluate_all_players(game).players[Color.RED].center_control == 15


def test_shared_context_matches_independent_on_many_random_positions():
    # More coverage than the 5-position test above, to catch rare
    # differences in positions with captures, pins and checks.
    for seed in range(10):
        for plies in (30, 55, 80):
            game = played_game(plies, seed)

            shared = evaluate_all_players(game).players

            for color in game.active_players:
                independent = evaluate_player(game, color)

                for f in fields(PlayerAssessment):
                    assert (
                        getattr(shared[color], f.name)
                        == getattr(independent, f.name)
                    ), f"seed={seed} plies={plies} {color.name} {f.name}"
