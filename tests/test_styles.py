"""
Tests for foursight.styles (the bot personalities).

Run from the project root:  python -m pytest tests/test_styles.py -v

Each behavior is shown on a small position built so that one style picks
a clearly different move from its alternatives; preconditions are
asserted with the engine's own rules.
"""

import pytest

from foursight.arena import RandomPlayer, play_game
from foursight.game import Game
from foursight.match import Event, Match
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import generate_all_legal_moves, is_in_check
from foursight.scoring import ScoringRules
from foursight.styles import (
    Hunter, Meddler, Revenant, Vulture, analyze, left_of,
)
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType
SEEDS = range(6)


def match_from(placements, turn=R):
    game = Game()

    for i, (color, ptype, square) in enumerate(placements):
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )

    game.turn = turn
    game.board.hash = compute_hash(game)

    return Match(game, ScoringRules(
        insufficient_material_draw=False,
        no_progress_draw_moves=0,
        repetition_draw=0,
    ))


def picks(player_factory, match):
    """The (from, to) chosen by several seeds of one style."""
    chosen = set()

    for seed in SEEDS:
        move = player_factory(seed).choose(match, None).action
        chosen.add((move.from_square, move.to_square))

    return chosen


# ---------------------------------------------------------------
# Shared analysis
# ---------------------------------------------------------------

def test_analyze_reports_capture_check_and_leaves_the_game_unchanged():
    match = match_from([
        (R, P.KING, "e4"), (R, P.ROOK, "d5"), (B, P.KING, "a8"),
        (G, P.KNIGHT, "d8"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    game = match.game
    before = (game.board.hash, game.turn, len(game.history), dict(game.points))

    move = next(m for m in match.legal_moves()
                if (m.from_square, m.to_square) == ("d5", "d8"))
    info = analyze(match, move, watch=B)

    assert info.victim_color is G and info.victim_points == 3
    assert info.victim_undefended
    assert B in info.checked
    assert info.watch_moves is not None and info.watch_moves > 0

    assert (game.board.hash, game.turn, len(game.history),
            dict(game.points)) == before


def test_analyze_flags_a_move_onto_an_attacked_square():
    match = match_from([
        (R, P.KING, "e4"), (R, P.ROOK, "d5"), (B, P.KING, "a8"),
        (B, P.ROOK, "g9"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    safe = next(m for m in match.legal_moves()
                if (m.from_square, m.to_square) == ("d5", "d6"))
    unsafe = next(m for m in match.legal_moves()
                  if (m.from_square, m.to_square) == ("d5", "d9"))

    assert analyze(match, safe).unsafe_cost == 0
    assert analyze(match, unsafe).unsafe_cost == 5


def test_left_of_skips_players_who_are_out():
    assert left_of(R, [R, B, Y, G]) == B
    assert left_of(R, [R, Y, G]) == Y
    assert left_of(G, [R, Y, G]) == R
    assert left_of(R, [R]) is None


# ---------------------------------------------------------------
# vulture
# ---------------------------------------------------------------

def vulture_position(yellow_rook):
    return match_from([
        (R, P.KING, "e4"), (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.ROOK, "g5"),
        (G, P.KING, "k6"), (G, P.ROOK, "d9"),
        (Y, P.KING, "j12"), (Y, P.ROOK, yellow_rook),
    ])


def test_vulture_takes_from_the_player_in_check():
    match = vulture_position("h8")           # checks blue along rank 8

    assert is_in_check(match.game.board, B)
    assert not is_in_check(match.game.board, G)
    assert picks(Vulture, match) == {("d5", "g5")}


def test_vulture_takes_from_the_other_player_when_that_one_is_in_check():
    match = vulture_position("h6")           # checks green along rank 6

    assert is_in_check(match.game.board, G)
    assert not is_in_check(match.game.board, B)
    assert picks(Vulture, match) == {("d5", "d9")}


def test_vulture_distress_counts_check_and_hanging_pieces():
    match = vulture_position("h8")
    vulture = Vulture(0)

    vulture.begin(match)

    assert vulture.distress[B] > vulture.distress[G] > 0
    assert vulture.distress[Y] == 0


# ---------------------------------------------------------------
# hunter
# ---------------------------------------------------------------

def test_hunter_checks_its_target_rather_than_taking_a_knight():
    match = match_from([
        (R, P.KING, "e4"), (R, P.ROOK, "d5"), (B, P.KING, "a8"),
        (G, P.KNIGHT, "h5"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    assert not is_in_check(match.game.board, R)

    chosen = picks(Hunter, match)

    # Both Rd8 and Ra5 check blue along a rank / file; neither takes the knight.
    assert chosen and chosen <= {("d5", "d8"), ("d5", "a5")}


def test_hunter_plays_the_mate_over_a_capture():
    # Blue's king on a8 is boxed in by rooks on ranks 7 and 9; Qf4-f8
    # checks along rank 8 and mates. The queen could also take a knight.
    match = match_from([
        (B, P.KING, "a8"), (R, P.ROOK, "h7"), (R, P.ROOK, "h9"),
        (R, P.QUEEN, "f4"), (R, P.KING, "e2"), (G, P.KNIGHT, "g4"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    game = match.game

    assert not is_in_check(game.board, B)

    mate = next(m for m in match.legal_moves()
                if (m.from_square, m.to_square) == ("f4", "f8"))
    game.make_move(mate)

    assert is_in_check(game.board, B)
    assert generate_all_legal_moves(game, B) == []

    game.undo_move()

    assert picks(Hunter, match) == {("f4", "f8")}

    # a mate is worth far more than any ordinary gain
    hunter = Hunter(0)
    hunter.begin(match)

    assert hunter.score(match, analyze(match, mate, watch=B)) > 90


def test_hunter_targets_the_player_on_its_left_or_the_weakest():
    match = match_from([
        (R, P.KING, "e4"), (B, P.KING, "a8"), (B, P.QUEEN, "b8"),
        (Y, P.KING, "j12"), (Y, P.PAWN, "j11"),
        (G, P.KING, "n8"),
    ])

    left = Hunter(0)
    left.begin(match)
    weakest = Hunter(0, target="weakest")
    weakest.begin(match)

    assert left.target is B
    assert weakest.target in (Y, G)          # blue has the most moves


def test_hunter_target_follows_turn_order_for_every_color():
    for color, expected in ((R, B), (B, Y), (Y, G), (G, R)):
        match = match_from([
            (R, P.KING, "e4"), (B, P.KING, "a8"),
            (Y, P.KING, "j12"), (G, P.KING, "k6"),
        ], turn=color)
        hunter = Hunter(0)
        hunter.begin(match)

        assert hunter.target is expected


def test_hunter_moves_pawns_toward_the_target_king():
    match = match_from([
        (R, P.KING, "e4"), (R, P.PAWN, "d2"), (R, P.PAWN, "k2"),
        (B, P.KING, "a8"), (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    hunter = Hunter(0)
    hunter.begin(match)

    toward = analyze(match, next(m for m in match.legal_moves()
                                 if (m.from_square, m.to_square) == ("d2", "d4")))
    away = analyze(match, next(m for m in match.legal_moves()
                               if (m.from_square, m.to_square) == ("k2", "k3")))

    # d2-d4 closes 2 squares on blue's king (a8); k2-k3 closes 1
    assert hunter.score(match, toward) > hunter.score(match, away)


# ---------------------------------------------------------------
# revenant
# ---------------------------------------------------------------

def revenant_position():
    return match_from([
        (R, P.KING, "e4"), (R, P.ROOK, "d5"),
        (Y, P.KING, "j12"), (Y, P.PAWN, "d9"),
        (B, P.KING, "a8"), (B, P.QUEEN, "g5"),
        (G, P.KING, "k6"),
    ])


def test_revenant_without_a_grudge_takes_the_biggest_capture():
    match = revenant_position()

    assert picks(Revenant, match) == {("d5", "g5")}


def test_revenant_goes_after_whoever_took_its_piece_even_for_a_pawn():
    match = revenant_position()
    match.events.append(
        Event(1, "capture", Y, 3, "RED KNIGHT", victim=R)
    )

    assert picks(Revenant, match) == {("d5", "d9")}


def test_revenant_remembers_the_worst_offender():
    match = revenant_position()
    match.events.append(Event(1, "capture", Y, 3, "", victim=R))
    match.events.append(Event(2, "capture", B, 5, "", victim=R))
    match.events.append(Event(3, "capture", Y, 1, "", victim=B))   # not red
    revenant = Revenant(0)

    revenant.begin(match)

    assert revenant.harm == {Y: 3, B: 5}
    assert revenant.target is B

    match.events.append(Event(4, "capture", Y, 3, "", victim=R))
    revenant.begin(match)

    assert revenant.harm == {Y: 6, B: 5}
    assert revenant.target is Y


def test_revenant_counts_multi_checks_against_it():
    match = revenant_position()
    match.events.append(
        Event(2, "multi_check", G, 5, "checks RED, BLUE")
    )
    revenant = Revenant(0)

    revenant.begin(match)

    assert revenant.harm == {G: 5}


def test_revenant_ignores_its_own_pieces_safety():
    match = revenant_position()
    match.events.append(Event(1, "capture", B, 3, "", victim=R))
    revenant = Revenant(0)
    revenant.begin(match)

    take = next(m for m in match.legal_moves()
                if (m.from_square, m.to_square) == ("d5", "g5"))
    info = analyze(match, take)
    calm = revenant.score(match, info)

    info.unsafe_cost = 99.0

    assert calm > 0
    assert revenant.score(match, info) == calm


# ---------------------------------------------------------------
# meddler
# ---------------------------------------------------------------

def meddler_position():
    return match_from([
        (R, P.KING, "e4"), (R, P.ROOK, "d5"),
        (G, P.KING, "k6"), (G, P.KNIGHT, "h5"),
        (Y, P.KING, "j12"), (Y, P.BISHOP, "d10"),
        (B, P.KING, "a8"),
    ])


def test_meddler_without_a_fight_takes_the_bigger_loose_piece():
    match = meddler_position()

    assert not is_in_check(match.game.board, R)

    assert picks(Meddler, match) == {("d5", "d10")}


def test_meddler_strikes_the_loser_of_a_fight_between_two_others():
    match = meddler_position()
    match.events.append(Event(1, "capture", B, 3, "", victim=G))

    meddler = Meddler(0)
    meddler.begin(match)

    assert meddler.weak == {G: 3.0}
    assert picks(Meddler, match) == {("d5", "h5")}


def test_meddler_ignores_old_fights():
    match = meddler_position()
    match.ply = 60
    match.events.append(Event(1, "capture", B, 3, "", victim=G))

    meddler = Meddler(0)
    meddler.begin(match)

    assert meddler.weak == {}


def test_meddler_ignores_fights_it_took_part_in():
    match = meddler_position()
    match.events.append(Event(1, "capture", R, 3, "", victim=G))

    meddler = Meddler(0)
    meddler.begin(match)

    assert meddler.weak == {}


# ---------------------------------------------------------------
# Whole games
# ---------------------------------------------------------------

def clockless():
    return 0.0


def test_all_four_styles_play_complete_games():
    for seed in range(3):
        players = {R: Vulture(seed), B: Hunter(seed),
                   Y: Revenant(seed), G: Meddler(seed)}
        outcome = play_game(players, None, max_plies=250, clock=clockless)

        assert outcome.result is not None
        assert abs(sum(outcome.result.placements.values()) - 10) < 1e-9


def test_style_games_are_reproducible():
    def run():
        players = {R: Vulture(1), B: Hunter(2), Y: Revenant(3), G: Meddler(4)}
        return play_game(players, None, max_plies=150, clock=clockless).result

    a, b = run(), run()

    assert a.points == b.points and a.plies == b.plies


def test_styles_beat_random_play_on_average():
    total = 0.0

    for seed in range(4):
        players = {R: Hunter(seed), B: RandomPlayer(seed),
                   Y: RandomPlayer(seed + 9), G: RandomPlayer(seed + 17)}
        outcome = play_game(players, None, max_plies=200, clock=clockless)
        total += outcome.result.placements[R]

    assert total / 4 < 2.5
