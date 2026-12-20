"""
Tests that search results are deterministic and that the parallel root
search agrees with the single-process best_move().

Run from the project root:  python -m pytest tests/test_parallel_search.py -v

These use the real evaluator, so they are kept to shallow depths.
"""

import random

import pytest

import foursight.search as search_module
from foursight.game import Game
from foursight.parallel_search import ParallelSearcher
from foursight.pieces import Color
from foursight.rules import generate_all_legal_moves
from foursight.search import best_move, order_moves, search
from foursight.zobrist import compute_hash


def make_position(seed, plies, shuffle_pieces=False):
    """Starting position + `plies` random LEGAL moves. Optionally
    reorder board._pieces afterwards (same position, different dict
    order)."""
    rng = random.Random(seed)
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)

    for _ in range(plies):
        moves = generate_all_legal_moves(game, game.turn)
        game.make_move(rng.choice(moves))
        game.next_turn()

    game.history.clear()

    if shuffle_pieces:
        items = list(game.board._pieces.items())
        random.Random(seed + 1).shuffle(items)
        game.board._pieces = dict(items)

    return game


def totals(position):
    return {c: a.total() for c, a in position.players.items()}


def sequential_best(game, depth, monkeypatch):
    """best_move() with a fixed search depth below each root move."""
    monkeypatch.setattr(
        search_module, "rounds_to_depth", lambda g, rounds: depth
    )
    game.tt = type(game.tt)()
    return best_move(game)


# ---------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    "seed, plies", [(1, 0), (1, 1), (2, 4), (3, 10), (4, 17), (5, 30)]
)
def test_move_order_does_not_depend_on_piece_dict_order(seed, plies):
    """
    The order moves are tried in must be the same whatever order the
    pieces sit in board._pieces. (Equal-scoring moves, including every
    quiet move, are ordered by squares.)
    """
    a = make_position(seed, plies)
    b = make_position(seed, plies, shuffle_pieces=True)

    assert list(a.board._pieces) != list(b.board._pieces)

    def ordered_keys(game):
        moves = generate_all_legal_moves(game, game.turn)
        order_moves(game, moves)
        return [(m.from_square, m.to_square, m.promotion) for m in moves]

    assert ordered_keys(a) == ordered_keys(b)


@pytest.mark.parametrize("seed, plies", [(1, 10), (2, 17), (3, 23), (4, 30)])
def test_search_does_not_depend_on_piece_dict_order(seed, plies):
    # Smoke test. In every position tried, results already matched
    # before move order was made canonical, so this alone would not
    # catch a regression; the test above does.
    a = make_position(seed, plies)
    b = make_position(seed, plies, shuffle_pieces=True)

    assert list(a.board._pieces) != list(b.board._pieces)

    assert totals(search(a, 1)) == totals(search(b, 1))


def test_deeper_search_does_not_depend_on_piece_dict_order():
    a = make_position(5, 6)
    b = make_position(5, 6, shuffle_pieces=True)

    assert totals(search(a, 2)) == totals(search(b, 2))


# ---------------------------------------------------------------
# Parallel == sequential
# ---------------------------------------------------------------

@pytest.fixture(scope="module")
def searcher():
    with ParallelSearcher(processes=2) as s:
        yield s


def same_answer(seq, par):
    move_s, score_s, assess_s, _ = seq
    move_p, score_p, assess_p, _ = par

    assert (move_p.from_square, move_p.to_square, move_p.promotion) == (
        move_s.from_square, move_s.to_square, move_s.promotion
    )
    assert score_p == score_s
    assert assess_p == assess_s


@pytest.mark.parametrize("seed, plies", [(1, 0), (2, 9), (3, 18), (4, 27)])
def test_parallel_matches_sequential_at_depth_1(
    seed, plies, searcher, monkeypatch
):
    game = make_position(seed, plies)

    seq = sequential_best(game, 1, monkeypatch)
    par = searcher.best_move(game, depth=1)

    same_answer(seq, par)


def test_parallel_matches_sequential_at_depth_2(searcher, monkeypatch):
    game = make_position(7, 5)

    seq = sequential_best(game, 2, monkeypatch)
    par = searcher.best_move(game, depth=2)

    same_answer(seq, par)


def test_parallel_search_visits_the_same_nodes(searcher, monkeypatch):
    # No transposition hits occur this early, so the work must match.
    game = make_position(1, 0)

    _, _, _, seq_stats = sequential_best(game, 2, monkeypatch)
    _, _, _, par_stats = searcher.best_move(game, depth=2)

    assert seq_stats.tt_hits == 0
    assert par_stats.nodes == seq_stats.nodes
    assert par_stats.evaluations == seq_stats.evaluations


def test_parallel_search_does_not_touch_the_callers_game(searcher):
    game = make_position(2, 9)
    hash_before = game.board.hash
    squares_before = {p.id: p.square for p in game.board.pieces()}
    turn_before = game.turn

    searcher.best_move(game, depth=1)

    assert game.board.hash == hash_before
    assert {p.id: p.square for p in game.board.pieces()} == squares_before
    assert game.turn == turn_before
    assert game.history == []


def test_returned_move_belongs_to_the_callers_board(searcher):
    game = make_position(3, 12)

    move, *_ = searcher.best_move(game, depth=1)

    assert move.piece is game.board.piece_at(move.from_square)


def test_searcher_can_be_reused_for_consecutive_positions(searcher):
    for seed in (11, 12, 13):
        game = make_position(seed, 8)
        move, *_ = searcher.best_move(game, depth=1)
        legal = {
            (m.from_square, m.to_square)
            for m in generate_all_legal_moves(game, game.turn)
        }
        assert (move.from_square, move.to_square) in legal


def test_no_legal_moves_raises_value_error(searcher):
    game = Game()   # empty board

    with pytest.raises(ValueError):
        searcher.best_move(game, depth=1)
