"""
Tests for the clocked parallel search (parallel_search.ClockedSearcher and
SearchPlayer(parallel=...)).

Run from the project root:  python -m pytest tests/test_clocked_parallel.py -v
Starting the worker processes takes a second or two, so a few tests share
one player.
"""

import time

import pytest

from foursight.arena import SearchPlayer
from foursight.match import Match, move_key
from foursight.parallel_search import ClockedSearcher
from foursight.pieces import Color, PieceType as P
from foursight.search import SearchTimeout
from tests.test_quiescence import match_from
from tests.test_blunders import HANGING

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


@pytest.fixture(scope="module")
def searcher():
    s = ClockedSearcher(2)
    yield s
    s.close()


def serial_scores(match, depth, **kw):
    player = SearchPlayer(depth, evaluator="placement", qdepth=1, **kw)
    player._prepare(match)
    moves = sorted(match.legal_moves(), key=move_key)

    return moves, player._score_root(match.game, moves, depth)


def test_parallel_scores_equal_serial_scores(searcher):
    match = Match()
    moves, expected = serial_scores(match, 2)

    SearchPlayer(2, evaluator="placement", qdepth=1)._prepare(match)
    searcher.prepare(match.game)
    got = searcher.score_root(match.game, moves, 2, time.time() + 600)

    assert got == pytest.approx(expected)


def test_pruned_moves_score_minus_infinity_in_parallel_too(searcher):
    match = match_from(HANGING)
    moves, expected = serial_scores(match, 1, prune=True)

    player = SearchPlayer(1, evaluator="placement", qdepth=1, prune=True)
    player._prepare(match)
    searcher.prepare(match.game)
    got = searcher.score_root(match.game, moves, 1, time.time() + 600)

    assert float("-inf") in expected
    assert got == pytest.approx(expected)


def test_a_passed_deadline_raises_and_leaves_nothing_behind(searcher):
    match = Match()
    moves, expected = serial_scores(match, 1)

    SearchPlayer(1, evaluator="placement", qdepth=1)._prepare(match)
    searcher.prepare(match.game)

    with pytest.raises(SearchTimeout):
        searcher.score_root(match.game, moves, 3, time.time() - 1)

    # The next search is not disturbed by the abandoned one.
    searcher.prepare(match.game)
    again = searcher.score_root(match.game, moves, 1, time.time() + 600)

    assert again == pytest.approx(expected)


def test_a_search_cut_off_while_running_raises_and_recovers(searcher):
    match = Match()
    moves, _ = serial_scores(match, 1)
    SearchPlayer(3, evaluator="placement", qdepth=2)._prepare(match)
    searcher.prepare(match.game)

    started = time.time()

    with pytest.raises(SearchTimeout):
        searcher.score_root(match.game, moves, 4, started + 0.3)

    assert time.time() - started < 5.0

    searcher.prepare(match.game)
    ok = searcher.score_root(match.game, moves, 1, time.time() + 600)

    assert len(ok) == len(moves)


def test_timed_parallel_player_plays_a_legal_move_within_its_time():
    match = Match()
    player = SearchPlayer(2, evaluator="placement", qdepth=2, timed=True,
                          movetime=1.0, parallel=2)

    try:
        started = time.perf_counter()
        move = player.choose(match, None).action
        took = time.perf_counter() - started
    finally:
        player.close()

    assert move_key(move) in {move_key(m) for m in match.legal_moves()}
    assert player.last_search["depth"] >= 1
    assert took < 1.0 + 1.5               # budget plus a check interval


def test_parallel_player_takes_a_free_piece():
    match = match_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.QUEEN, "g5"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])
    player = SearchPlayer(1, evaluator="placement", qdepth=2, parallel=2)

    try:
        move = player.choose(match, None).action
    finally:
        player.close()

    assert (move.from_square, move.to_square) == ("d5", "g5")
