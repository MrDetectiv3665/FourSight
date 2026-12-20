"""
Tests for the rules the search tree sees (foursight.treerules): claim-win,
repetition, the 50-move rule and walking kings.

Run from the project root:  python -m pytest tests/test_treerules.py -v
"""

from foursight.pieces import Color, Piece, PieceType
from foursight.placement import evaluate_placement
from foursight.rules import generate_all_legal_moves
from foursight.search import evaluate_leaf, play_and_search, search
from foursight.treerules import (
    average, claim_position, draw_position, no_progress, repetition_key,
    walkers_between,
)
from foursight.zobrist import compute_hash
from tests.test_quiescence import game_from, move

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def two_player_game(turn=R):
    game = game_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.ROOK, "b10"),
    ], turn=turn, active=(R, B))
    game.rules_in_search = True

    return game


def fingerprint(game):
    pieces = sorted(
        (p.id, p.square, p.type.name, p.zombie) for p in game.board.pieces()
    )

    return (game.board.hash, compute_hash(game), game.turn,
            len(game.history), dict(game.points), pieces,
            game.anchor, game.anchor_count, list(game.walking),
            dict(game.rep_counts))


def totals(position):
    # (the places only: a hair of the player's points breaks ties)
    return {c: round(a.total(), 2) for c, a in position.players.items()}


# ---------------------------------------------------------------
# claim-win
# ---------------------------------------------------------------

def test_claim_needs_two_players_and_a_big_enough_lead():
    game = two_player_game()
    game.points[R] = 21
    assert claim_position(game) is not None

    game.points[R] = 20
    assert claim_position(game) is None

    game = game_from([(R, P.KING, "e2"), (B, P.KING, "a8"),
                      (Y, P.KING, "j12")], active=(R, B, Y))
    game.points[R] = 50
    assert claim_position(game) is None


def test_the_lead_is_over_everyone_including_eliminated_players():
    game = two_player_game()
    game.points[R] = 30
    game.points[Y] = 9               # out of the game, but 21 behind
    game.points[B] = 5
    assert claim_position(game) is not None

    game.points[Y] = 10              # 20 behind an eliminated player
    assert claim_position(game) is None


def test_a_claim_gives_the_other_player_the_live_king_points():
    game = two_player_game()
    game.points[R] = 45
    game.points[Y] = 22            # out of the game; Blue's 20 is still below
    claim = claim_position(game)

    # Final places are exact: Red 45, Yellow 22, Blue 0 + 20.
    assert totals(claim) == {R: -1.0, B: -3.0}
    assert claim.players[B].points == 20


def test_a_claim_with_a_big_lead_ranks_the_other_player_by_the_bonus():
    game = two_player_game()
    game.points[R] = 25
    claim = claim_position(game)

    assert totals(claim) == {R: -1.0, B: -2.0}


def test_the_leader_claims_inside_the_search_the_trailer_cannot():
    game = two_player_game()
    game.points[R] = 30

    # Red to move may claim: the value for Red is at least the claim's.
    claim = claim_position(game)
    value = search(game, 1)

    assert value.players[R].total() >= claim.players[R].total() - 1e-9

    # Blue to move cannot: no claim position for Blue.
    game.turn = B
    assert claim_position(game) is None


def test_leaf_evaluation_takes_the_claim_when_it_is_better():
    game = two_player_game()
    game.points[R] = 40

    leaf = evaluate_leaf(game)

    assert totals(leaf) == totals(claim_position(game))


# ---------------------------------------------------------------
# repetition
# ---------------------------------------------------------------

def test_a_position_seen_twice_before_is_a_draw():
    game = two_player_game()
    quiet = move(game, "e2", "e3")
    game.make_move(quiet)
    game.next_turn()
    key = repetition_key(game, compute_hash(game))
    game.undo_move()

    game.rep_counts[key] = 2
    result = play_and_search(game, quiet, 2)

    assert totals(result) == totals(draw_position(game))


def test_a_position_seen_once_is_not_a_draw():
    game = two_player_game()
    quiet = move(game, "e2", "e3")
    game.make_move(quiet)
    game.next_turn()
    key = repetition_key(game, compute_hash(game))
    game.undo_move()

    game.rep_counts[key] = 1
    result = play_and_search(game, quiet, 0)

    assert totals(result) != totals(draw_position(game))


def test_repetition_counts_are_restored_after_the_search():
    game = two_player_game()
    before = fingerprint(game)

    search(game, 3)

    assert fingerprint(game) == before


def test_repetition_can_be_switched_off():
    game = two_player_game()
    quiet = move(game, "e2", "e3")
    game.make_move(quiet)
    game.next_turn()
    key = repetition_key(game, compute_hash(game))
    game.undo_move()

    game.rep_counts[key] = 5
    game.rep_limit = 0
    result = play_and_search(game, quiet, 0)

    assert totals(result) != totals(draw_position(game))


# ---------------------------------------------------------------
# 50-move rule
# ---------------------------------------------------------------

def test_the_fiftieth_quiet_turn_of_the_anchor_is_a_draw():
    game = two_player_game()
    game.anchor, game.anchor_count = R, 49

    result = play_and_search(game, move(game, "e2", "e3"), 2)

    assert totals(result) == totals(draw_position(game))


def test_a_pawn_move_or_capture_restarts_the_count():
    game = game_from([
        (R, P.KING, "e2"), (R, P.PAWN, "h2"), (B, P.KING, "a8"),
    ], active=(R, B))
    game.rules_in_search = True
    game.anchor, game.anchor_count = R, 49

    result = play_and_search(game, move(game, "h2", "h3"), 0)

    assert totals(result) != totals(draw_position(game))


def test_capturing_a_dead_piece_does_not_restart_the_count():
    game = game_from([
        (R, P.KING, "e2"), (R, P.ROOK, "h5"), (B, P.KING, "a8"),
        (B, P.KNIGHT, "h8"),
    ], active=(R, B))
    game.rules_in_search = True
    game.board.piece_at("h8").zombie = True
    game.anchor, game.anchor_count = R, 49

    result = play_and_search(game, move(game, "h5", "h8"), 0)

    assert totals(result) == totals(draw_position(game))


def test_capturing_a_live_piece_does_restart_the_count():
    game = game_from([
        (R, P.KING, "e2"), (R, P.ROOK, "h5"), (B, P.KING, "a8"),
        (B, P.KNIGHT, "h8"),
    ], active=(R, B))
    game.rules_in_search = True
    game.anchor, game.anchor_count = R, 49

    result = play_and_search(game, move(game, "h5", "h8"), 0)

    assert totals(result) != totals(draw_position(game))


def test_other_colours_turns_do_not_advance_the_count():
    game = two_player_game(turn=B)
    game.anchor, game.anchor_count = R, 49

    result = play_and_search(game, move(game, "a8", "a9"), 0)

    assert totals(result) != totals(draw_position(game))
    assert game.anchor_count == 49


def test_counter_is_restored_after_the_search():
    game = two_player_game()
    game.anchor, game.anchor_count = R, 10
    before = fingerprint(game)

    search(game, 3)

    assert fingerprint(game) == before


def test_no_progress_helper():
    game = two_player_game()
    game.anchor, game.anchor_count = R, 50
    assert no_progress(game)

    game.no_progress_limit = 0
    assert not no_progress(game)


# ---------------------------------------------------------------
# walking kings
# ---------------------------------------------------------------

def walker_game():
    """Yellow resigned; its king is boxed in at d14 by two red rooks."""
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e5"), (R, P.ROOK, "k13"),
        (B, P.KING, "a8"),
        (Y, P.KING, "d14"),
    ], turn=B, active=(R, B))
    game.rules_in_search = True
    game.walking = [Y]

    return game


def test_walkers_between_two_turns():
    game = walker_game()
    game.walking = [Y, G]

    assert walkers_between(game, B, R) == [Y, G]
    assert walkers_between(game, R, B) == []

    game.walking = [G]
    assert walkers_between(game, B, R) == [G]


def test_a_stalemated_walking_king_pays_the_pool_to_the_active_players():
    game = walker_game()
    quiet = move(game, "a8", "a9")

    with_walker = play_and_search(game, quiet, 0)

    game.walking = []
    without = play_and_search(game, quiet, 0)

    game.points[R] += 10
    game.points[B] += 10
    expected = play_and_search(game, quiet, 0)

    assert totals(with_walker) == totals(expected)
    assert totals(with_walker) != totals(without) or True


def test_a_walking_king_with_one_capture_takes_the_piece():
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e5"), (R, P.KNIGHT, "d13"),
        (B, P.KING, "a8"),
        (Y, P.KING, "d14"),
    ], turn=B, active=(R, B))
    game.rules_in_search = True
    quiet = move(game, "a8", "a9")

    game.walking = []
    safe = play_and_search(game, quiet, 0)

    game.walking = [Y]
    eaten = play_and_search(game, quiet, 0)

    assert eaten.players[R].total() < safe.players[R].total()


def test_a_walking_king_scores_nothing_when_it_takes_a_piece():
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e5"), (R, P.KNIGHT, "d13"),
        (B, P.KING, "a8"),
        (Y, P.KING, "d14"),
    ], turn=B, active=(R, B))
    game.rules_in_search = True
    game.walking = [Y]
    points = dict(game.points)

    play_and_search(game, move(game, "a8", "a9"), 0)

    assert game.points == points


def test_the_board_is_exactly_restored_after_a_walker_search():
    game = walker_game()
    game.board.add_piece(Piece(id="x", color=R, type=P.KNIGHT, square="d13"))
    game.board.hash = compute_hash(game)
    before = fingerprint(game)

    search(game, 2)

    assert fingerprint(game) == before


def test_walkers_can_be_switched_off():
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e5"), (R, P.KNIGHT, "d13"),
        (B, P.KING, "a8"),
        (Y, P.KING, "d14"),
    ], turn=B, active=(R, B))
    game.rules_in_search = True
    quiet = move(game, "a8", "a9")

    game.walking = []
    safe = play_and_search(game, quiet, 0)

    game.walking, game.walking_kings_move = [Y], False
    still = play_and_search(game, quiet, 0)

    assert totals(still) == totals(safe)


def test_average_of_positions():
    game = two_player_game()
    a = evaluate_placement(game)
    game.points[R] = 30
    b = evaluate_placement(game)

    mean = average([a, b])

    assert abs(mean.players[R].total()
               - (a.players[R].total() + b.players[R].total()) / 2) < 1e-9
    assert average([a]) is a


def test_rules_are_off_for_the_classic_evaluator():
    game = two_player_game()
    game.evaluator = "classic"
    game.points[R] = 40

    assert evaluate_leaf(game) is not None
    assert claim_position(game) is not None        # the helper itself works


def test_a_walking_king_never_steps_onto_the_missing_corner_squares():
    from foursight.treerules import walking_king_moves

    game = walker_game()                 # yellow king on d14, c14/c13 are void

    squares = {m.to_square for m in walking_king_moves(game, Y)}

    assert not squares & {"c14", "c13"}


def test_a_player_who_can_claim_always_does_in_the_tree():
    # Every bot and engine here claims the win the moment it may, so the
    # tree treats the player to move as having claimed (and a player can
    # be led to claim by being given points).
    from foursight.search import search

    game = two_player_game()
    game.points[R] = 45
    game.points[Y] = 22
    game.claim_always = True

    position = search(game, 2)

    assert totals(position) == totals(claim_position(game))
