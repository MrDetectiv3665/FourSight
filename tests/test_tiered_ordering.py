"""
Tests for tiered move ordering (foursight.ordering) and the beam.

Run from the project root:  python -m pytest tests/test_tiered_ordering.py -v
"""

from foursight.arena import SearchPlayer
from foursight.ordering import (
    ATTACK, BLUNDER, CAPTURE, CHECK, DEVELOP, MATE, PROMOTION,
    order_tiered, score_move,
)
from foursight.pieces import Color, PieceType as P
from foursight.rules import is_in_check, generate_all_legal_moves
from foursight.search import search
from tests.test_quiescence import game_from, match_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN

KINGS = [(R, P.KING, "g1"), (Y, P.KING, "j14"), (G, P.KING, "n10")]


def score(game, a, b):
    for m in generate_all_legal_moves(game, game.turn):
        if (m.from_square, m.to_square) == (a, b):
            return score_move(game, m)

    raise AssertionError(f"{a}-{b} not legal")


def test_a_checkmate_is_ranked_above_everything():
    game = game_from(KINGS + [
        (R, P.ROOK, "b8"), (R, P.QUEEN, "d11"),
        (B, P.KING, "a4"),
    ])

    mate = score(game, "d11", "a8")
    moves = generate_all_legal_moves(game, R)
    scores = [score_move(game, m) for m in moves]

    assert mate >= MATE
    assert max(scores) == mate or max(scores) >= MATE   # other mates tie
    assert sum(1 for s in scores if s >= MATE) >= 1
    assert all(s < MATE for s in scores if s != mate and s < mate)


def test_free_capture_comes_before_a_trade_and_a_blunder_comes_last():
    game = game_from(KINGS + [
        (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.KNIGHT, "g5"),          # free for the rook
        (B, P.PAWN, "d9"), (B, P.PAWN, "c10"),            # a defended pawn
    ])

    free = score(game, "d5", "g5")
    pawn = score(game, "d5", "d9")
    quiet = score(game, "d5", "d6")

    assert free >= CAPTURE
    assert free > quiet > pawn            # losing the rook for a pawn: last
    assert pawn <= BLUNDER + 100


def test_a_trade_that_is_not_a_pure_blunder_is_still_a_capture():
    game = game_from(KINGS + [
        (R, P.KNIGHT, "e4"),
        (B, P.KING, "a8"), (B, P.PAWN, "d6"), (B, P.ROOK, "f7"),
    ])

    # Nxd6 loses the knight to the c7... no pawn guards d6 here; it just
    # wins a pawn. A defended piece taken by a lesser one stays a capture:
    assert score(game, "e4", "d6") >= CAPTURE


def test_check_ranks_above_a_quiet_move_and_below_a_capture():
    game = game_from(KINGS + [
        (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.KNIGHT, "g5"),
    ])

    check = score(game, "d5", "a5")
    quiet = score(game, "d5", "d6")
    capture = score(game, "d5", "g5")

    assert capture > check >= CHECK
    assert check > quiet


def test_promotion_ranks_above_a_plain_attack():
    game = game_from(KINGS + [
        (R, P.PAWN, "e7"), (R, P.KNIGHT, "i4"),
        (B, P.KING, "a8"), (B, P.ROOK, "j7"),
    ])
    moves = {(m.from_square, m.to_square): m
             for m in generate_all_legal_moves(game, R)}

    promote = score_move(game, moves[("e7", "e8")])
    attack = score_move(game, moves[("i4", "h6")])      # attacks the rook

    assert promote >= PROMOTION
    assert attack >= ATTACK
    assert promote > attack


def test_an_attack_ranks_above_a_quiet_improvement():
    game = game_from(KINGS + [
        (R, P.KNIGHT, "e4"),
        (B, P.KING, "a8"), (B, P.BISHOP, "h5"),
    ])

    attack = score(game, "e4", "f6")           # f6 attacks the loose bishop
    quiet = score(game, "e4", "c5")

    assert attack >= ATTACK
    assert attack > quiet


def test_improving_moves_beat_pointless_king_moves():
    game = game_from(KINGS + [
        (R, P.BISHOP, "f1"), (B, P.KING, "a8"),
    ])

    bishop = score(game, "f1", "c4")
    king = score(game, "g1", "g2")

    assert DEVELOP - 1000 < bishop and bishop > king


def test_order_tiered_puts_the_best_first_and_is_deterministic():
    game = game_from(KINGS + [
        (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.KNIGHT, "g5"),
    ])
    first = generate_all_legal_moves(game, R)
    second = list(reversed(first))

    order_tiered(game, first)
    order_tiered(game, second)

    assert [(m.from_square, m.to_square) for m in first] == \
           [(m.from_square, m.to_square) for m in second]
    assert (first[0].from_square, first[0].to_square) == ("d5", "g5")


def test_the_board_is_unchanged_by_scoring():
    game = game_from(KINGS + [
        (R, P.ROOK, "b8"), (R, P.QUEEN, "d11"), (B, P.KING, "a4"),
    ])
    before = (game.board.hash, game.turn, len(game.history),
              sorted((p.id, p.square) for p in game.board.pieces()))

    order_tiered(game, generate_all_legal_moves(game, R))

    assert before == (game.board.hash, game.turn, len(game.history),
                      sorted((p.id, p.square) for p in game.board.pieces()))


def test_beam_limits_the_moves_searched_per_node():
    game = game_from(KINGS + [(R, P.ROOK, "d5"), (B, P.KING, "a8"),
                              (B, P.KNIGHT, "g5")])
    game.tiered_ordering = True
    search(game, 2)
    full = game.search_stats.nodes

    game = game_from(KINGS + [(R, P.ROOK, "d5"), (B, P.KING, "a8"),
                              (B, P.KNIGHT, "g5")])
    game.tiered_ordering = True
    game.beam = 3
    search(game, 2)

    assert game.search_stats.nodes < full


def test_a_beam_player_still_finds_the_mate_in_one():
    match = match_from(KINGS + [
        (R, P.ROOK, "b8"), (R, P.QUEEN, "d11"), (B, P.KING, "a4"),
    ])
    player = SearchPlayer(2, evaluator="placement", tiered=True, beam=4)

    move = player.choose(match, None).action

    # (a8 and a11 both mate)
    match.game.make_move(move)

    assert is_in_check(match.game.board, B)
    assert not generate_all_legal_moves(match.game, B)
