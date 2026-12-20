"""
Tests for the engine-speed and time-management changes: the capture-only
move generator, the beam schedule, king-safety evaluation terms, the time
factor and the new spec tokens.

Run from the project root:  python -m pytest tests/test_engine_speed.py -v
"""

from foursight.arena import time_factor
from foursight.botspecs import make_factory
from foursight.pieces import Color, PieceType
from foursight.placement import PlacementParams, strengths_of
from foursight.rules import (
    generate_all_legal_moves, generate_legal_live_captures, has_legal_move,
)
from tests.test_quiescence import game_from, match_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def keys(moves):
    return sorted((m.from_square, m.to_square, str(m.promotion))
                  for m in moves)


def test_live_captures_match_the_full_move_list():
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e4"), (R, P.KNIGHT, "f5"),
        (R, P.PAWN, "h2"),
        (B, P.KING, "a8"), (B, P.PAWN, "e8"), (B, P.BISHOP, "g7"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"), (G, P.PAWN, "g3"),
    ])
    full = [
        m for m in generate_all_legal_moves(game, R)
        if m.captured_piece is not None and not m.captured_piece.zombie
    ]

    assert keys(generate_legal_live_captures(game, R)) == keys(full)
    assert keys(full)                          # there are some


def test_a_pinned_piece_may_not_capture_off_its_line():
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "g4"),
        (B, P.KING, "a8"), (B, P.PAWN, "h5"), (B, P.ROOK, "g9"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    full = [
        m for m in generate_all_legal_moves(game, R)
        if m.captured_piece is not None
    ]

    assert keys(generate_legal_live_captures(game, R)) == keys(full)


def test_has_legal_move():
    game = game_from([
        (R, P.KING, "g1"), (B, P.KING, "a8"), (Y, P.KING, "j14"),
        (G, P.KING, "n10"),
    ])

    assert has_legal_move(game, R)


def test_beam_schedule_narrows_deeper_nodes():
    wide = make_factory("placement:1:sched8-4-3")(1)
    assert wide.beam_schedule == (8, 4, 3)
    assert wide.beam == 8
    assert make_factory("placement:2")(1).beam_schedule is None


def test_beam_schedule_changes_the_search_size():
    match = match_from([
        (R, P.KING, "g1"), (R, P.QUEEN, "e4"), (R, P.ROOK, "d1"),
        (B, P.KING, "a8"), (B, P.QUEEN, "b9"), (B, P.ROOK, "a10"),
        (Y, P.KING, "j14"), (Y, P.QUEEN, "i12"), (G, P.KING, "n10"),
        (G, P.QUEEN, "m8"),
    ])

    plain = make_factory("placement:3:0:beam8")(1)
    plain.mate_seconds = 0
    narrow = make_factory("placement:3:0:sched8-3-2")(1)
    narrow.mate_seconds = 0

    plain.choose(match, None)
    narrow.choose(match, None)

    # (untimed: compare the search statistics left on the game)
    assert (
        narrow_nodes(match, narrow) < narrow_nodes(match, plain)
    )


def narrow_nodes(match, bot):
    bot.choose(match, None)

    return match.game.search_stats.nodes


def test_king_safety_terms_are_off_by_default_and_work_when_on():
    game = game_from([
        (R, P.KING, "g1"), (R, P.PAWN, "f2"), (R, P.PAWN, "g2"),
        (R, P.PAWN, "h2"),
        (B, P.KING, "a8"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
        (B, P.QUEEN, "g4"),
    ])
    game.points = {c: 0 for c in Color}

    off = strengths_of(game, PlacementParams())[R]
    on = strengths_of(
        game, PlacementParams(king_cover_weight=0.5, king_pressure_weight=1.0)
    )[R]

    # three pawns around the king (+1.5) and a queen within 3 squares (-1)
    assert abs((on - off) - 0.5) < 1e-9


def test_spec_tokens_set_king_safety_and_movetime():
    bot = make_factory("placement:auto:kc0.2:kp0.1:mt0.5")(1)

    assert bot.params.king_cover_weight == 0.2
    assert bot.params.king_pressure_weight == 0.1
    assert bot.movetime == 0.5
    assert make_factory("placement:auto")(1).params.king_cover_weight == 0.0


def test_time_factor_gives_more_time_to_tactics_and_less_to_quiet_openings():
    quiet = match_from([
        (R, P.KING, "g1"), (R, P.PAWN, "e2"), (B, P.KING, "a8"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    moves = generate_all_legal_moves(quiet.game, R)

    assert time_factor(quiet.game, moves, 4) == 0.6
    assert time_factor(quiet.game, moves, 60) == 1.0

    fight = match_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e4"), (B, P.KING, "a8"),
        (B, P.PAWN, "e8"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    moves = generate_all_legal_moves(fight.game, R)

    assert time_factor(fight.game, moves, 60) == 1.3
