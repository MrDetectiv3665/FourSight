"""
Tests for PlacementParams.exact_end: when one player is left standing the
places are the final ranking by points, not a logistic guess.
"""

from foursight.arena import SearchPlayer
from foursight.pieces import Color, PieceType
from foursight.placement import PlacementParams, evaluate_placement, final_places
from foursight.rules import generate_all_legal_moves
from foursight.search import evaluate_mate
from tests.test_quiescence import game_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType

# Red's rook mates Green's king on n8 (boxed in by its own pawns) with Rh8;
# Red and Green are the only two left.
PIECES = [
    (R, P.KING, "h1"), (R, P.ROOK, "h5"),
    (G, P.KING, "n8"), (G, P.PAWN, "n7"), (G, P.PAWN, "n9"),
    (G, P.PAWN, "m7"), (G, P.PAWN, "m9"),
]


def two_left(red, green):
    game = game_from(PIECES, turn=R, active=(R, G))
    game.points.update({R: red, B: 0, Y: 0, G: green})

    return game


def mate_value(game, params):
    game.eval_params = params
    mating = next(m for m in generate_all_legal_moves(game, R)
                  if (m.from_square, m.to_square) == ("h5", "h8"))
    game.make_move(mating)
    value = evaluate_mate(game, R, [G]).players[R].expected_place
    game.undo_move()

    return value


def test_final_places_rank_by_points_and_share_ties():
    game = game_from(PIECES, turn=R, active=(R, G))
    game.points.update({R: 30, B: 10, Y: 30, G: 5})
    places = final_places(game)

    assert places == {R: 1.5, Y: 1.5, B: 3.0, G: 4.0}


def test_a_mate_that_ends_the_game_ahead_is_place_one_exactly():
    exact = PlacementParams(exact_end=True)
    plain = PlacementParams()

    assert mate_value(two_left(40, 50), exact) == 1.0     # 60 beats 50
    assert mate_value(two_left(40, 50), plain) > 1.0      # the old guess


def test_a_mate_that_ends_the_game_behind_is_place_two():
    # 20 points are not enough to pass a 30-point lead
    game = two_left(10, 50)
    game.eval_params = PlacementParams(exact_end=True)

    assert mate_value(game, game.eval_params) == 2.0


def test_an_unfinished_game_is_still_a_guess():
    game = game_from(PIECES + [(Y, P.KING, "j14")], turn=R,
                     active=(R, Y, G))
    game.points.update({R: 40, B: 0, Y: 0, G: 50})
    value = evaluate_placement(game, PlacementParams(exact_end=True),
                               out=(G,)).players[R].expected_place

    assert 1.0 < value < 3.0


def test_exact_end_is_off_by_default_and_a_spec_token_turns_it_on():
    from foursight.botspecs import make_factory

    assert PlacementParams().exact_end is False
    assert make_factory("placement:auto:tm2")(1).params.exact_end is False
    assert make_factory("placement:auto:tm2:exactend")(1).params.exact_end


def test_a_mate_in_one_beats_a_mate_in_two_when_both_win_the_game():
    game = two_left(40, 50)
    game.eval_params = PlacementParams(exact_end=True)
    player = SearchPlayer(2, 0, evaluator="placement", params=game.eval_params)
    moves = generate_all_legal_moves(game, R)
    scores = player._score_root(game, moves, 2)
    best = max(range(len(moves)), key=lambda i: scores[i])

    assert (moves[best].from_square, moves[best].to_square) == ("h5", "h8")
