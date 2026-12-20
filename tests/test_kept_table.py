"""
Tests for keeping the transposition table between moves (SearchPlayer with
the placement evaluator): faster, and the same answers as a fresh table.

Run from the project root:  python -m pytest tests/test_kept_table.py -v
"""

from foursight.arena import MAX_TABLE_ENTRIES, SearchPlayer
from foursight.match import Match, move_key


def play_some(match, moves):
    mover = SearchPlayer(1, 5, evaluator="placement", qdepth=1, mate_seconds=0)

    for _ in range(moves):
        match.play(mover.choose(match, None).action)


def scores(player, match):
    player._prepare(match)
    moves = sorted(match.legal_moves(), key=move_key)

    return player._score_root(match.game, moves, 2)


def test_scores_with_a_kept_table_equal_scores_with_a_fresh_one():
    match = Match()
    kept = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                        mate_seconds=0, keep_table=True)
    fresh = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                         mate_seconds=0, keep_table=False)

    for _ in range(3):
        assert scores(kept, match) == scores(fresh, match)
        play_some(match, 4)           # a round of moves by somebody else


def test_the_table_is_kept_and_used_on_the_next_turn():
    match = Match()
    player = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                          mate_seconds=0, keep_table=True)
    scores(player, match)
    table = player._table
    stored = len(table.table)
    play_some(match, 4)
    scores(player, match)

    assert player._table is table
    assert len(table.table) > stored
    # (No hits are expected at this depth: see SearchPlayer._table_for.)


def test_without_keep_table_every_move_starts_empty():
    match = Match()
    player = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                          mate_seconds=0, keep_table=False)
    scores(player, match)
    first = player._table
    play_some(match, 4)
    scores(player, match)

    assert player._table is not first


def test_a_new_game_starts_a_new_table():
    player = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                          mate_seconds=0)
    match = Match()
    play_some(match, 6)
    scores(player, match)
    old = player._table

    scores(player, Match())            # ply 0 again: another game

    assert player._table is not old


def test_a_table_that_grew_too_big_is_dropped():
    player = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                          mate_seconds=0)
    match = Match()
    scores(player, match)
    player._table.table = {i: (0, None) for i in range(MAX_TABLE_ENTRIES + 1)}
    old = player._table
    play_some(match, 4)
    player._prepare(match)

    assert player._table is not old


def test_other_evaluators_do_not_keep_a_table():
    player = SearchPlayer(2, 1, evaluator="classic")
    match = Match()
    player._prepare(match)
    first = player._table
    play_some(match, 4)
    player._prepare(match)

    assert player._table is not first


def test_a_result_from_before_a_player_left_is_not_reused_after():
    from foursight.search import search

    match = Match()
    player = SearchPlayer(2, 1, evaluator="placement", qdepth=1,
                          mate_seconds=0, keep_table=True)
    player._prepare(match)
    game = match.game
    search(game, 1)
    table = game.tt
    stored = dict(table.table)

    game.active_players = [c for c in game.active_players
                           if c.name != "GREEN"]
    game.search_stats.tt_hits = 0
    search(game, 1)

    assert game.search_stats.tt_hits == 0           # nothing carried over
    assert len(table.table) > len(stored)


def test_the_table_is_not_kept_by_default():
    assert SearchPlayer(2, 1, evaluator="placement").keep_table is False
