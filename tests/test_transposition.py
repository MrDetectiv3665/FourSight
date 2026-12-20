"""
Tests for the depth-aware TranspositionTable and its use in search().

Run from the project root:  python -m pytest tests/test_transposition.py -v

These tests are about search and table logic, not evaluation quality,
so search() is given a cheap evaluator (piece count per player). The
real evaluator is covered by tests/test_evaluation.py. This keeps the
suite fast: the real evaluation costs roughly 50 ms per position.
"""

import pytest

import foursight.search as search_module
from foursight.evaluation import PlayerAssessment, PositionEvaluation
from foursight.game import Game
from foursight.pieces import Color
from foursight.search import search
from foursight.searchstats import SearchStats
from foursight.transposition import TranspositionTable
from foursight.zobrist import compute_hash


# ---------------------------------------------------------------
# The table itself
# ---------------------------------------------------------------

def test_missing_key_returns_none():
    assert TranspositionTable().lookup(123, 1) is None


def test_same_or_lower_depth_hits():
    tt = TranspositionTable()
    tt.store(1, "result", depth=3)

    assert tt.lookup(1, 3) == "result"
    assert tt.lookup(1, 2) == "result"
    assert tt.lookup(1, 0) == "result"


def test_shallow_entry_does_not_answer_deeper_search():
    tt = TranspositionTable()
    tt.store(1, "shallow", depth=1)

    assert tt.lookup(1, 2) is None
    assert tt.lookup(1, 4) is None


def test_shallower_store_does_not_overwrite_deeper_entry():
    tt = TranspositionTable()
    tt.store(1, "deep", depth=4)
    tt.store(1, "shallow", depth=1)

    assert tt.lookup(1, 4) == "deep"


def test_deeper_store_replaces_shallower_entry():
    tt = TranspositionTable()
    tt.store(1, "shallow", depth=1)
    tt.store(1, "deep", depth=3)

    assert tt.lookup(1, 3) == "deep"


# ---------------------------------------------------------------
# search() using the table
# ---------------------------------------------------------------

@pytest.fixture(autouse=True)
def cheap_evaluation(monkeypatch):
    def cheap(game):
        return PositionEvaluation(
            {
                color: PlayerAssessment(
                    material=sum(1 for _ in game.board.pieces_of_color(color))
                )
                for color in game.active_players
            }
        )

    monkeypatch.setattr(search_module, "evaluate_all_players", cheap)


def fresh_game():
    game = Game()
    game.board.load_starting_position()
    game.board.hash = compute_hash(game)
    return game


def test_shallow_search_result_is_not_reused_for_deeper_search():
    game = fresh_game()

    search(game, 1)

    game.search_stats = SearchStats()
    search(game, 2)

    # If the depth-1 root entry had been returned, only one node
    # would have been visited.
    assert game.search_stats.nodes > 1


def test_repeating_the_same_search_hits_the_table():
    game = fresh_game()

    first = search(game, 1)

    game.search_stats = SearchStats()
    second = search(game, 1)

    assert game.search_stats.nodes == 1
    assert game.search_stats.tt_hits == 1
    assert second is first


def test_search_leaves_board_hash_and_turn_unchanged():
    game = fresh_game()
    h0 = game.board.hash

    search(game, 2)

    assert game.turn == Color.RED
    assert game.board.hash == h0
    assert game.board.hash == compute_hash(game)
