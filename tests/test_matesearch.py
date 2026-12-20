"""
Tests for the two-player mating search (foursight.matesearch).

Run from the project root:  python -m pytest tests/test_matesearch.py -v
"""

from foursight.arena import SearchPlayer
from foursight.matesearch import lone_king_target, mating_move
from foursight.pieces import Color, PieceType as P
from tests.test_quiescence import game_from, match_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


def duel(placements, turn=R):
    game = game_from(placements, active=(R, B))
    game.turn = turn
    game.rep_counts = {}

    return game


QUEEN_ENDGAME = [(R, P.KING, "g6"), (R, P.QUEEN, "d4"), (B, P.KING, "g13")]


def test_the_target_is_the_lone_king():
    game = duel([(R, P.KING, "g6"), (R, P.ROOK, "d4"), (B, P.KING, "g13")])

    assert lone_king_target(game, R) == B


def test_no_target_with_other_pieces_left():
    game = duel([(R, P.KING, "g6"), (R, P.ROOK, "d4"), (B, P.KING, "g13"),
                 (B, P.KNIGHT, "h13")])

    assert lone_king_target(game, R) is None


def test_no_target_without_a_queen_or_rook():
    game = duel([(R, P.KING, "g6"), (R, P.BISHOP, "d4"), (B, P.KING, "g13")])

    assert lone_king_target(game, R) is None


def three_kings(extra=()):
    game = game_from([(R, P.KING, "g6"), (R, P.ROOK, "d4"),
                      (B, P.KING, "g13"), (Y, P.KING, "a8"), *extra],
                     active=(R, B, Y))
    game.turn = R
    game.rep_counts = {}

    return game


def test_with_two_lone_kings_one_is_picked_and_kept():
    game = three_kings()

    assert lone_king_target(game, R) in (B, Y)
    assert lone_king_target(game, R, prefer=Y) == Y
    assert lone_king_target(game, R, prefer=B) == B


def test_no_target_when_any_opponent_has_pieces():
    game = three_kings([(Y, P.KNIGHT, "b8")])

    assert lone_king_target(game, R) is None


def test_mates_a_lone_king_with_another_still_on_the_board():
    game = game_from([(R, P.KING, "g6"), (R, P.QUEEN, "f4"),
                      (B, P.KING, "a8"), (Y, P.KING, "m10")],
                     active=(R, B, Y))
    game.turn = R
    game.rep_counts = {}

    move, depth, nodes = mating_move(game, R, seconds=3, prefer=B)

    assert mating_move.target == B
    assert move.piece.color is R


def test_does_not_hang_the_queen_to_the_other_king():
    game = game_from([(R, P.KING, "g6"), (R, P.QUEEN, "c9"),
                      (B, P.KING, "g13"), (Y, P.KING, "b8")],
                     active=(R, B, Y))
    game.turn = R
    game.rep_counts = {}

    move, depth, nodes = mating_move(game, R, seconds=1, prefer=B)

    game.make_move(move)

    assert not any(
        piece.type is P.QUEEN and piece.square in
        [m.to_square for m in __import__("foursight.rules", fromlist=["x"])
         .generate_all_legal_moves(game, Y)]
        for piece in game.board.pieces_of_color(R)
    )


def test_dead_pieces_do_not_count_as_defenders():
    game = duel([(R, P.KING, "g6"), (R, P.ROOK, "d4"), (B, P.KING, "g13"),
                 (B, P.KNIGHT, "h13")])
    game.board.piece_at("h13").zombie = True

    assert lone_king_target(game, R) == B


def test_it_is_only_our_move_to_find():
    game = duel([(R, P.KING, "g6"), (R, P.ROOK, "d4"), (B, P.KING, "g13")],
                turn=B)

    assert lone_king_target(game, R) is None


# Blue's king on h14 is held by Red's king on h12 (g13, h13, i13); the
# rook on d13 mates by going to d14.
BACK_RANK = [(R, P.KING, "h12"), (R, P.ROOK, "d13"), (B, P.KING, "h14")]


def test_it_plays_a_mate_in_one():
    from foursight.rules import generate_all_legal_moves, is_in_check

    game = duel(BACK_RANK)

    move, depth, _ = mating_move(game, R, seconds=3.0)

    assert (move.from_square, move.to_square) == ("d13", "d14")
    game.make_move(move)
    game.next_turn()
    assert is_in_check(game.board, B)
    assert generate_all_legal_moves(game, B) == []


def test_it_never_stalemates_the_lone_king():
    import random

    from foursight.rules import generate_all_legal_moves, is_in_check

    rng = random.Random(5)
    squares = [
        chr(ord("a") + c) + str(r + 1) for r in range(14) for c in range(14)
        if not ((r <= 2 or r >= 11) and (c <= 2 or c >= 11))
    ]
    checked = 0

    while checked < 12:
        a, b, c = rng.sample(squares, 3)
        game = duel([(R, P.KING, a), (R, P.QUEEN, b), (B, P.KING, c)])
        near = max(abs(ord(a[0]) - ord(c[0])), abs(int(a[1:]) - int(c[1:])))

        if near < 2 or is_in_check(game.board, B) or is_in_check(game.board, R):
            continue

        move, _, _ = mating_move(game, R, seconds=0.15)
        game.make_move(move)
        game.next_turn()
        checked += 1

        assert generate_all_legal_moves(game, B) or is_in_check(game.board, B)


def test_the_board_is_restored_after_the_search():
    game = duel(QUEEN_ENDGAME)
    before = (game.board.hash, game.turn, len(game.history))

    mating_move(game, R, seconds=0.2)

    assert (game.board.hash, game.turn, len(game.history)) == before


def test_returns_none_when_there_is_nothing_to_mate():
    game = game_from([(R, P.KING, "g6"), (R, P.QUEEN, "d4"),
                      (B, P.KING, "g13"), (B, P.QUEEN, "d12")],
                     active=(R, B))
    game.rep_counts = {}

    assert mating_move(game, R) is None


def test_a_queen_endgame_is_mated_within_thirty_moves():
    from foursight.arena import play_game
    from foursight.match import Match
    from foursight.scoring import ScoringRules

    game = duel(QUEEN_ENDGAME)
    rules = ScoringRules(insufficient_material_draw=False)
    players = {
        R: SearchPlayer(1, 1, evaluator="placement", mate_seconds=0.5),
        B: SearchPlayer(1, 2, evaluator="placement", mate_seconds=0),
    }

    outcome = play_game(players, None, rules, max_plies=60, game=game)

    assert outcome.match.eliminated.get(B) == "checkmate"
    assert outcome.result.points[R] >= 20


def test_search_player_uses_the_mate_search_in_such_endgames():
    match = match_from(QUEEN_ENDGAME)
    player = SearchPlayer(1, 1, evaluator="placement", mate_seconds=0.3)
    match.game.active_players = [R, B]

    player.choose(match, None)

    assert player.last_search.get("mate_search") is True


def _stalemating_positions(count):
    """Random queen endgames in which Red has a move that stalemates Blue."""
    import random

    from foursight.rules import generate_all_legal_moves, is_in_check

    rng = random.Random(11)
    squares = [
        chr(ord("a") + c) + str(r + 1) for r in range(14) for c in range(14)
        if not ((r <= 2 or r >= 11) and (c <= 2 or c >= 11))
    ]
    found = []

    while len(found) < count:
        a, b, c = rng.sample(squares, 3)
        game = duel([(R, P.KING, a), (R, P.QUEEN, b), (B, P.KING, c)])

        if is_in_check(game.board, B) or is_in_check(game.board, R):
            continue

        for move in generate_all_legal_moves(game, R):
            game.make_move(move)
            game.next_turn()
            stalemate = (
                not generate_all_legal_moves(game, B)
                and not is_in_check(game.board, B)
            )
            game.undo_move()

            if stalemate:
                found.append((a, b, c))
                break

    return found


def test_it_avoids_a_move_that_stalemates_the_lone_king():
    from foursight.rules import generate_all_legal_moves, is_in_check

    for a, b, c in _stalemating_positions(5):
        game = duel([(R, P.KING, a), (R, P.QUEEN, b), (B, P.KING, c)])

        move, _, _ = mating_move(game, R, seconds=0.3)
        game.make_move(move)
        game.next_turn()

        assert generate_all_legal_moves(game, B) or is_in_check(game.board, B)


def test_a_search_cut_off_at_once_still_answers_and_restores_the_board():
    game = duel(QUEEN_ENDGAME)
    before = (game.board.hash, game.turn, len(game.history))

    move, depth, _ = mating_move(game, R, seconds=0.0)

    assert depth <= 2 and move is not None      # cut off in iteration 2 or 3
    assert (game.board.hash, game.turn, len(game.history)) == before


# --- giving the last rook up to end the game while ahead -------------------

def kings_only(points, draw_points=10):
    game = game_from([(R, P.KING, "g6"), (B, P.KING, "g13"),
                      (Y, P.KING, "a8")], active=(R, B, Y))
    game.turn = B
    game.rep_counts = {}
    game.draw_points = draw_points
    game.points = {R: 0, B: 0, Y: 0, G: 0, **points}

    return game


def value_of(game):
    from foursight.matesearch import _Search

    search = _Search(game, R, B, deadline=float("inf"))

    return search.value(3, float("-inf"), float("inf"), 1)


def test_only_kings_left_while_clearly_first_is_worth_a_lot():
    from foursight.matesearch import SAC_VALUE

    assert value_of(kings_only({R: 40, B: 10, Y: 20, G: 5})) == SAC_VALUE


def test_only_kings_left_with_a_thin_lead_is_not_taken():
    from foursight.matesearch import SAC_MIN_LEAD

    thin = kings_only({R: 20, B: 10, Y: 20 - SAC_MIN_LEAD + 1, G: 0})

    assert value_of(thin) < 0


def test_only_kings_left_while_behind_throws_the_win_away():
    assert value_of(kings_only({R: 10, B: 30, Y: 0, G: 0})) < -1000


def test_a_dead_player_with_more_points_counts_against_the_lead():
    # Green is out but has the most points: the draw would not make us first.
    assert value_of(kings_only({R: 40, B: 0, Y: 0, G: 50})) < 0


def test_the_draw_points_go_to_the_players_in_not_to_those_out():
    # 25 against Green's 30 (Green is out): the 10 draw points put us ahead
    # by exactly the minimum lead.
    from foursight.matesearch import SAC_VALUE

    assert value_of(kings_only({R: 25, B: 0, Y: 0, G: 30})) == SAC_VALUE
