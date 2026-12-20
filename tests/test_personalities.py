"""
Tests for foursight.personalities and the player roster in tools/play.py.

Run from the project root:  python -m pytest tests/test_personalities.py -v
"""

import importlib.util
import os

import pytest

from foursight.arena import RandomPlayer, play_game
from foursight.game import Game
from foursight.match import Match
from foursight.personalities import (
    LONG_NAMES, REGISTRY, Chameleon, Context, Phase,
)
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import generate_all_legal_moves, is_in_check
from foursight.scoring import ScoringRules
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


def picks(name, match):
    chosen = set()

    for seed in SEEDS:
        move = REGISTRY[name](seed).choose(match, None).action
        chosen.add((move.from_square, move.to_square))

    return chosen


def clockless():
    return 0.0


# ---------------------------------------------------------------
# Roster
# ---------------------------------------------------------------

def test_roster_has_every_listed_personality():
    assert len(REGISTRY) >= 65


def test_every_long_name_points_at_a_real_personality():
    for long_name, short in LONG_NAMES.items():
        assert short in REGISTRY, (long_name, short)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_personality_plays_a_game(name):
    players = {R: REGISTRY[name](1), B: RandomPlayer(2),
               Y: REGISTRY[name](3), G: RandomPlayer(4)}

    outcome = play_game(players, None, max_plies=70, clock=clockless)

    assert outcome.result is not None
    assert abs(sum(outcome.result.placements.values()) - 10) < 1e-9


@pytest.mark.parametrize("name", ["cham", "phase", "diplo", "snowball",
                                  "killer", "vulture"])
def test_games_are_reproducible(name):
    def run():
        players = {R: REGISTRY[name](1), B: REGISTRY["hunter"](2),
                   Y: REGISTRY[name](3), G: RandomPlayer(4)}
        return play_game(players, None, max_plies=90, clock=clockless).result

    a, b = run(), run()

    assert a.points == b.points and a.plies == b.plies


# ---------------------------------------------------------------
# Characteristic behavior
# ---------------------------------------------------------------

def test_berserker_takes_a_defended_pawn_with_a_rook_but_cautious_ones_do_not():
    match = match_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.PAWN, "g5"), (B, P.KNIGHT, "f7"),
        (Y, P.KING, "j12"), (Y, P.BISHOP, "g9"), (G, P.KING, "k6"),
    ])

    assert picks("berserk", match) == {("d5", "g5")}

    for name in ("saver", "turtle", "pacif"):
        assert ("d5", "g5") not in picks(name, match), name


def test_speedrunner_promotes_instead_of_capturing():
    match = match_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"), (R, P.PAWN, "e7"),
        (B, P.KING, "a8"), (B, P.KNIGHT, "g5"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    assert picks("speed", match) == {("e7", "e8")}
    assert picks("berserk", match) == {("d5", "g5")}


def test_executioner_mates_where_berserker_grabs_material():
    match = match_from([
        (B, P.KING, "a8"), (R, P.ROOK, "h7"), (R, P.ROOK, "h9"),
        (R, P.QUEEN, "f4"), (R, P.KING, "e2"), (G, P.KNIGHT, "g4"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    game = match.game

    for seed in SEEDS:
        move = REGISTRY["exec"](seed).choose(match, None).action
        game.make_move(move)

        mated = (is_in_check(game.board, B)
                 and generate_all_legal_moves(game, B) == [])

        game.undo_move()

        assert mated, (move.from_square, move.to_square)

    assert picks("berserk", match) == {("f4", "g4")}


# ---------------------------------------------------------------
# Phase shifter and chameleon
# ---------------------------------------------------------------

def start_match():
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)

    return Match(game)


def test_phase_shifter_moves_through_phases_and_can_go_back():
    match = start_match()
    phase = Phase(0)
    pieces = list(match.game.board.pieces())

    assert phase.phase_of(Context(match)) == "opening"

    # kill all of green and four yellow pawns: ~31% of the pieces gone
    gone = [p for p in pieces if p.color is G] + [
        p for p in pieces if p.color is Y and p.type is P.PAWN
    ][:4]

    for piece in gone:
        piece.zombie = True

    assert phase.phase_of(Context(match)) == "middle"

    for piece in gone:                       # not irreversible
        piece.zombie = False

    assert phase.phase_of(Context(match)) == "opening"


def test_phase_shifter_is_in_the_endgame_with_two_players_left():
    match = start_match()
    match.resign(B)

    # three left: blue's dead pieces count as captured, but not an endgame
    assert Phase(0).phase_of(Context(match)) == "middle"

    match.resign(Y)

    assert Phase(0).phase_of(Context(match)) == "end"          # two left


def test_chameleon_switches_mode_only_for_a_clear_advantage():
    cham = Chameleon(0)
    cham.mode = "opportunist"

    def scores(**values):
        base = {m: 0 for m in Chameleon.MODES}
        base.update(values)
        cham.activation = lambda ctx: base

    scores(opportunist=50, anti=60)
    cham.profile(None)
    assert cham.mode == "opportunist"        # only 10 better: stay

    scores(opportunist=50, anti=65)
    cham.profile(None)
    assert cham.mode == "anti"               # 15 better: switch

    scores(opportunist=50, anti=65, defensive=70)
    cham.profile(None)
    assert cham.mode == "anti"               # 5 better than current: stay

    assert cham.profile(None) is Chameleon.MODES["anti"]


def test_chameleon_activation_reads_the_situation():
    match = start_match()
    cham = Chameleon(0)
    ctx = Context(match)
    act = cham.activation(ctx)

    assert set(act) == set(Chameleon.MODES)
    assert all(0 <= v <= 100 for v in act.values())
    assert act["defensive"] == 0 and act["anti"] == 0


# ---------------------------------------------------------------
# tools/play.py helpers
# ---------------------------------------------------------------

def load_play():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "tools", "play.py")
    spec = importlib.util.spec_from_file_location("play_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_next_game_number_never_reuses_a_file(tmp_path):
    play = load_play()

    assert play.next_game_number(str(tmp_path / "missing")) == 1
    assert play.next_game_number(str(tmp_path)) == 1

    for name in ("game_1.pgn", "game_7.pgn", "game_x.pgn", "notes.txt",
                 "game_3.txt"):
        (tmp_path / name).write_text("")

    assert play.next_game_number(str(tmp_path)) == 8


def test_play_tool_accepts_short_and_long_names():
    play = load_play()

    for spec in ("vulture", "hunter:weakest", "assassin", "Chameleon",
                 "cham", "placement:1", "search:1", "random", "greedy"):
        assert play.make_factory(spec)(1) is not None

    with pytest.raises(SystemExit):
        play.make_factory("nonsense")


def test_new_style_bots_play_legal_moves():
    from foursight.botspecs import make_factory
    from foursight.match import Match

    for name in ("forklift", "invader", "bodyguard", "kingbreaker", "promoter"):
        assert name in REGISTRY
        match = Match()
        move = make_factory(name)(1).choose(match, None).action
        assert move in list(match.legal_moves())
