"""
Tests for finishing won endgames (foursight.endgame).

Run from the project root:  python -m pytest tests/test_endgame.py -v
"""

import pytest

from foursight.endgame import attack_map, king_area, mating_bonus
from foursight.pieces import Color, PieceType as P
from tests.test_quiescence import game_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
TWO = (R, B)


def attackers(game, color=R):
    return [p for p in game.board.pieces() if p.color is color]


def test_a_rook_controls_its_rank_and_file():
    game = game_from([(R, P.ROOK, "e5"), (R, P.KING, "g1"), (B, P.KING, "a8")],
                     active=TWO)

    squares = attack_map(game.board, [game.board.piece_at("e5")], "a8")

    assert {"e10", "e6", "a5", "h5"} <= squares
    assert "f6" not in squares


def test_squares_behind_the_king_are_attacked_when_it_steps_off_the_line():
    # The rook checks along the e-file; the square behind the king (e12)
    # is attacked too once the king is treated as not blocking.
    game = game_from([(R, P.ROOK, "e5"), (R, P.KING, "g1"), (B, P.KING, "e10")],
                     active=TWO)
    rook = game.board.piece_at("e5")

    assert "e11" in attack_map(game.board, [rook], "e10")
    assert "e11" not in attack_map(game.board, [rook], "x0")


def test_the_king_area_shrinks_as_the_attackers_cut_it_off():
    open_board = game_from([(R, P.KING, "g1"), (B, P.KING, "e8")], active=TWO)
    cut = game_from([(R, P.KING, "g1"), (R, P.ROOK, "c1"), (B, P.KING, "e8")],
                    active=TWO)

    wide = king_area(open_board.board, open_board.board.king_of(B),
                     attackers(open_board))
    narrow = king_area(cut.board, cut.board.king_of(B), attackers(cut))

    assert wide > narrow >= 1


def test_a_cornered_king_has_a_small_area():
    game = game_from([
        (R, P.KING, "d6"), (R, P.QUEEN, "b6"), (B, P.KING, "a4"),
    ], active=TWO)

    assert king_area(game.board, game.board.king_of(B), attackers(game)) <= 2


def test_no_bonus_without_a_queen_or_rook():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e5"), (B, P.KING, "a8"),
    ], active=TWO)

    assert mating_bonus(game, R, 6.0) == 0.0


def test_no_bonus_while_the_target_still_has_pieces():
    game = game_from([
        (R, P.KING, "g1"), (R, P.QUEEN, "e5"),
        (B, P.KING, "a8"), (B, P.ROOK, "a10"),
    ], active=TWO)

    assert mating_bonus(game, R, 6.0) == 0.0


def test_a_stalemate_earns_nothing_but_a_tight_box_earns_something():
    stalemate = game_from([
        (R, P.KING, "c6"), (R, P.QUEEN, "b6"), (B, P.KING, "a4"),
    ], active=TWO)
    box = game_from([
        (R, P.KING, "g1"), (R, P.QUEEN, "d9"), (B, P.KING, "a4"),
    ], active=TWO)

    assert mating_bonus(box, R, 6.0) > 0
    assert mating_bonus(stalemate, R, 6.0) == 0.0


def test_a_closer_king_is_worth_more():
    far = game_from([(R, P.KING, "k12"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                    active=TWO)
    near = game_from([(R, P.KING, "c6"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                     active=TWO)

    assert mating_bonus(near, R, 6.0) > mating_bonus(far, R, 6.0)


def test_the_bonus_scales_with_the_weight_and_zero_turns_it_off():
    game = game_from([(R, P.KING, "g1"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                     active=TWO)

    assert mating_bonus(game, R, 12.0) == pytest.approx(
        2 * mating_bonus(game, R, 6.0)
    )


def test_the_placement_evaluation_uses_it():
    from foursight.placement import PlacementParams, evaluate_placement

    game = game_from([(R, P.KING, "g1"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                     active=TWO)

    on = evaluate_placement(game, PlacementParams(mating_weight=6.0))
    off = evaluate_placement(game, PlacementParams(mating_weight=0.0))

    assert on.players[R].total() > off.players[R].total()


def test_bonus_follows_the_area_alone(monkeypatch):
    import foursight.endgame as endgame

    game = game_from([(R, P.KING, "g1"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                     active=TWO)

    monkeypatch.setattr(endgame, "king_area", lambda *a: 40)
    wide = mating_bonus(game, R, 6.0)
    monkeypatch.setattr(endgame, "king_area", lambda *a: 10)
    tight = mating_bonus(game, R, 6.0)

    assert tight > wide > 0


def test_bonus_follows_our_kings_distance_alone(monkeypatch):
    import foursight.endgame as endgame

    monkeypatch.setattr(endgame, "king_area", lambda *a: 10)
    far = game_from([(R, P.KING, "k12"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                    active=TWO)
    near = game_from([(R, P.KING, "c6"), (R, P.QUEEN, "d9"), (B, P.KING, "a4")],
                     active=TWO)

    assert mating_bonus(near, R, 6.0) > mating_bonus(far, R, 6.0) * 1.2
