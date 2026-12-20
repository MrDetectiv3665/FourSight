"""
Tests for capture resolution and the rules the search now sees:
multi-check points and insufficient-material draws.

Run from the project root:  python -m pytest tests/test_quiescence.py -v
"""

import pytest

from foursight.placement import PlacementParams

from foursight.arena import SearchPlayer
from foursight.draws import insufficient_material
from foursight.game import Game
from foursight.match import Match
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import generate_all_legal_moves
from foursight.scoring import ScoringRules
from foursight.search import evaluate_leaf, quiesce, search
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def game_from(placements, turn=R, active=(R, B, Y, G)):
    game = Game()

    for i, (color, ptype, square) in enumerate(placements):
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square)
        )

    game.turn = turn
    game.active_players = list(active)
    game.board.hash = compute_hash(game)
    game.evaluator = "placement"

    return game


def move(game, a, b):
    for m in generate_all_legal_moves(game, game.turn):
        if (m.from_square, m.to_square) == (a, b):
            return m

    raise AssertionError(f"{a}-{b} not legal")


def choose(match, depth, qdepth, seed=0):
    player = SearchPlayer(depth, seed, evaluator="placement", qdepth=qdepth)

    return player.choose(match, None).action


def match_from(placements, turn=R, active=(R, B, Y, G)):
    game = game_from(placements, turn, active)
    game.evaluator = "classic"

    return Match(game, ScoringRules(
        insufficient_material_draw=False,
        no_progress_draw_moves=0,
        repetition_draw=0,
    ))


# A red rook can take a blue pawn that a blue queen defends.
POISONED_PAWN = [
    (R, P.KING, "e2"), (R, P.ROOK, "d5"),
    (B, P.KING, "a8"), (B, P.PAWN, "g5"), (B, P.QUEEN, "g9"),
    (Y, P.KING, "j12"), (G, P.KING, "k6"),
]


# ---------------------------------------------------------------
# Capture resolution
# ---------------------------------------------------------------

def test_without_capture_resolution_the_rook_takes_the_poisoned_pawn():
    # One ply deep the search ends right after the capture and cannot
    # see blue's queen take the rook.
    match = match_from(POISONED_PAWN)
    chosen = choose(match, 1, 0)

    assert (chosen.from_square, chosen.to_square) == ("d5", "g5")


def test_with_capture_resolution_the_rook_leaves_the_pawn_alone():
    match = match_from(POISONED_PAWN)

    for seed in range(4):
        chosen = choose(match, 1, 4, seed)

        assert (chosen.from_square, chosen.to_square) != ("d5", "g5")


def test_capture_resolution_still_takes_a_free_piece():
    match = match_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.QUEEN, "g5"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    chosen = choose(match, 1, 4)

    assert (chosen.from_square, chosen.to_square) == ("d5", "g5")


# A red knight can take a blue pawn on d6 that only GREEN (the last of
# the three opponents to move) can punish with a rook along the 6th rank.
HANGS_TO_THE_THIRD_PLAYER = [
    (R, P.KING, "g1"), (R, P.KNIGHT, "e4"),
    (B, P.KING, "a8"), (B, P.PAWN, "d6"),
    (Y, P.KING, "j14"), (G, P.KING, "n10"), (G, P.ROOK, "n6"),
]


def test_a_piece_that_only_the_third_player_can_take_is_not_hung():
    match = match_from(HANGS_TO_THE_THIRD_PLAYER)

    # Without capture resolution the pawn looks free...
    chosen = choose(match, 1, 0)
    assert (chosen.from_square, chosen.to_square) == ("e4", "d6")

    # ...with it, Blue and Yellow have nothing but Green's rook does.
    for seed in range(4):
        chosen = choose(match, 1, 3, seed)

        assert (chosen.from_square, chosen.to_square) != ("e4", "d6")


def test_quiesce_returns_the_static_evaluation_when_nothing_can_be_taken():
    game = game_from([
        (R, P.KING, "e2"), (B, P.KING, "a8"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    stand = evaluate_leaf(game)
    result = quiesce(game, 4)

    for color in (R, B, Y, G):
        assert result.players[color].total() == stand.players[color].total()


def test_quiesce_leaves_the_game_unchanged():
    game = game_from(POISONED_PAWN)
    before = (game.board.hash, game.turn, len(game.history),
              dict(game.points))

    quiesce(game, 4)

    assert (game.board.hash, game.turn, len(game.history),
            dict(game.points)) == before


def test_quiesce_sees_the_recapture():
    game = game_from(POISONED_PAWN)
    game.make_move(move(game, "d5", "g5"))
    game.next_turn()                       # blue to move

    stand = evaluate_leaf(game)
    resolved = quiesce(game, 4)

    # Blue's queen takes the rook: better for blue than standing pat.
    assert resolved.players[B].total() > stand.players[B].total()
    assert resolved.players[R].total() < stand.players[R].total()


def test_quiesce_depth_zero_does_not_search():
    game = game_from(POISONED_PAWN)
    game.make_move(move(game, "d5", "g5"))
    game.next_turn()

    stand = evaluate_leaf(game)
    flat = quiesce(game, 0)

    assert flat.players[B].total() == stand.players[B].total()


def test_search_uses_quiescence_only_when_asked():
    game = game_from(POISONED_PAWN)
    game.make_move(move(game, "d5", "g5"))
    game.next_turn()

    plain = search(game, 0)
    game.q_depth = 4
    resolved = search(game, 0)

    assert resolved.players[B].total() > plain.players[B].total()


def test_dead_pieces_are_not_captures_for_quiescence():
    game = game_from(POISONED_PAWN, active=(R, Y, G))
    game.board.piece_at("g5").zombie = True
    without = game_from(
        [p for p in POISONED_PAWN if p[2] != "g5"], active=(R, Y, G)
    )

    # (a position of bare kings would trigger the mating bonus: switch it off)
    game.eval_params = without.eval_params = PlacementParams(mating_weight=0.0)

    result = quiesce(game, 4)
    expected = quiesce(without, 4)

    assert result.players[R].total() == expected.players[R].total()


def test_dead_pieces_are_not_even_tried_as_captures():
    game = game_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ], active=(R, Y, G))
    game.board.add_piece(Piece(id="dead", color=B, type=P.QUEEN,
                               square="g5", zombie=True))
    game.board.hash = compute_hash(game)

    assert any(m.captured_piece is not None
               for m in generate_all_legal_moves(game, R))

    quiesce(game, 4)

    assert game.search_stats.evaluations == 1    # one quiet leaf, no lines


def test_capture_breadth_limits_the_captures_tried():
    placements = [
        (R, P.KING, "e2"), (R, P.ROOK, "d5"), (B, P.KING, "a8"),
        (B, P.PAWN, "g5"), (B, P.KNIGHT, "d9"), (B, P.BISHOP, "d3"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ]
    counts = {}

    for breadth in (1, 3):
        game = game_from(placements)
        game.q_breadth = breadth
        quiesce(game, 1)
        counts[breadth] = game.search_stats.evaluations

    assert counts[3] > counts[1]


# ---------------------------------------------------------------
# Multi-check points inside the search
# ---------------------------------------------------------------

def check_position(mover_type):
    return [
        (R, mover_type, "f4"), (R, P.KING, "e2"),
        (B, P.KING, "a8"), (Y, P.KING, "k8"), (G, P.KING, "k6"),
    ]


@pytest.mark.parametrize("mover, expected", [
    (P.ROOK, 1), (P.QUEEN, 1), (P.DENOTED_QUEEN, 1),
])
def test_make_move_scores_a_double_check_when_asked(mover, expected):
    game = game_from(check_position(mover))
    game.rules_in_search = True
    before = dict(game.points)

    game.make_move(move(game, "f4", "f8"))

    assert game.points[R] - before[R] == expected

    game.undo_move()

    assert game.points == before


def test_make_move_scores_nothing_extra_by_default():
    game = game_from(check_position(P.ROOK))

    game.make_move(move(game, "f4", "f8"))

    assert game.points[R] == 0


def test_triple_check_points_and_single_check_nothing():
    triple = game_from(check_position(P.ROOK)[:-1] + [(G, P.KING, "f12")])
    triple.rules_in_search = True

    triple.make_move(move(triple, "f4", "f8"))

    assert triple.points[R] == 5

    single = game_from([
        (R, P.ROOK, "f4"), (R, P.KING, "e2"), (B, P.KING, "a8"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    single.rules_in_search = True
    single.make_move(move(single, "f4", "f8"))

    assert single.points[R] == 0


def test_placement_search_goes_for_the_double_check():
    match = match_from(check_position(P.ROOK))

    chosen = choose(match, 1, 0)

    assert (chosen.from_square, chosen.to_square) == ("f4", "f8")


# ---------------------------------------------------------------
# Insufficient material draws
# ---------------------------------------------------------------

KINGS = [(R, P.KING, "e2"), (B, P.KING, "a8"),
         (Y, P.KING, "j12"), (G, P.KING, "k6")]


def test_insufficient_material_rules():
    assert insufficient_material(game_from(KINGS))

    # with more than two players left, a knight keeps the game going
    assert not insufficient_material(game_from(
        KINGS + [(R, P.KNIGHT, "f5")]
    ))

    two = (R, B)
    base = [(R, P.KING, "e2"), (B, P.KING, "a8")]

    assert insufficient_material(
        game_from(base + [(R, P.KNIGHT, "f5")], active=two))
    assert insufficient_material(
        game_from(base + [(R, P.BISHOP, "f5")], active=two))
    assert insufficient_material(
        game_from(base + [(R, P.KNIGHT, "f5"), (B, P.KNIGHT, "g5")],
                  active=two))
    assert not insufficient_material(
        game_from(base + [(R, P.KNIGHT, "f5"), (B, P.BISHOP, "g5")],
                  active=two))
    assert not insufficient_material(
        game_from(base + [(R, P.ROOK, "f5")], active=two))
    assert not insufficient_material(
        game_from(base + [(R, P.PAWN, "f5")], active=two))


def test_leaf_scores_the_draw_points_only_when_rules_are_on():
    game = game_from(KINGS)

    plain = evaluate_leaf(game)

    game.rules_in_search = True
    drawn = evaluate_leaf(game)

    assert all(a.points == 0 for a in plain.players.values())
    assert all(a.points == 10 for a in drawn.players.values())


def test_capturing_the_last_piece_is_scored_as_a_draw_in_the_search():
    # The red king can take blue's last knight: kings only, a draw, so
    # both players still in the game get the 10 draw points.
    game = game_from(
        [(R, P.KING, "e2"), (B, P.KING, "a8"), (B, P.KNIGHT, "f3")],
        active=(R, B),
    )
    game.points = {R: 30, B: 0, Y: 0, G: 0}
    game.rules_in_search = True

    game.make_move(move(game, "e2", "f3"))
    game.next_turn()

    after = evaluate_leaf(game)

    assert after.players[R].points == 30 + 3 + 10
    assert after.players[B].points == 10


def test_game_layer_and_search_agree_on_insufficient_material():
    for placements, active in [
        (KINGS, (R, B, Y, G)),
        (KINGS + [(R, P.KNIGHT, "f5")], (R, B, Y, G)),
        ([(R, P.KING, "e2"), (B, P.KING, "a8"), (R, P.BISHOP, "f5")], (R, B)),
        ([(R, P.KING, "e2"), (B, P.KING, "a8"), (R, P.ROOK, "f5")], (R, B)),
    ]:
        game = game_from(placements, active=active)
        match = Match(game, ScoringRules(no_progress_draw_moves=0,
                                         repetition_draw=0))

        assert (match.over and match.result.reason ==
                "insufficient_material") == insufficient_material(game)


def test_qsee_skips_a_capture_that_loses_material():
    """A rook taking a defended pawn is a loss; with q_filter the quick
    capture list leaves it out, without it the capture is listed."""
    from foursight.pieces import Color, PieceType as PT
    from foursight.search import quick_captures
    game = game_from([
        (Color.RED, PT.KING, "g1"), (Color.RED, PT.ROOK, "e1"),
        (Color.BLUE, PT.KING, "a8"), (Color.BLUE, PT.PAWN, "e5"),
        (Color.BLUE, PT.BISHOP, "f6"),
        (Color.YELLOW, PT.KING, "j14"), (Color.GREEN, PT.KING, "n10"),
    ])
    game.turn = Color.RED
    game.quick_q_order = True
    game.q_breadth = 3
    game.q_filter = False
    plain = [(m.from_square, m.to_square) for m in quick_captures(game, Color.RED)]
    game.q_filter = True
    kept = [(m.from_square, m.to_square) for m in quick_captures(game, Color.RED)]
    assert ("e1", "e5") in plain
    assert ("e1", "e5") not in kept
