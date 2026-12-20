"""
Parallel root-move search.

best_move() searches each legal root move one after another. The root
moves are independent of each other, so they can be searched in
different processes at the same time. The answer is the same as the
single-process best_move(); only the time changes (roughly divided by
the number of processes).

    from foursight.parallel_search import ParallelSearcher

    if __name__ == "__main__":              # required on Windows
        with ParallelSearcher() as searcher:
            move, score, assessment, stats = searcher.best_move(game)

Keep the searcher open across a whole game: starting the worker
processes costs about a second, searching afterwards does not.

Notes
    - Workers are started with the "spawn" method on every platform, so
      behavior is the same on Windows, Linux and macOS.
    - Each worker gets a copy of the position WITHOUT move history or
      transposition table, so a search never touches your Game.
    - Moves are matched between processes by (from, to, promotion), not
      by list position.
    - Each worker has its own transposition table, so a position reached
      under two root moves handled by different workers is searched
      twice. The table has never produced a hit at the depths tried so
      far, so nothing is lost today.
    - Raises ValueError if the player to move has no legal moves
      (best_move() would crash in that case).
"""

import copy
import multiprocessing
import os
import pickle
import time

from foursight.rules import generate_all_legal_moves, is_in_check
from foursight.search import (
    DEFAULT_SEARCH_ROUNDS,
    SearchTimeout,
    order_moves,
    play_and_search,
    rounds_to_depth,
    search,
)
from foursight.searchstats import SearchStats
from foursight.transposition import TranspositionTable
from foursight.zobrist import compute_hash


def _move_key(move):
    return (move.from_square, move.to_square, move.promotion)


# ---------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------

_worker = {"token": None, "game": None}


def _search_root_move(task):
    token, payload, key, depth = task

    if _worker["token"] != token:
        game = pickle.loads(payload)
        game.board.hash = compute_hash(game)
        _worker["game"] = game
        _worker["token"] = token

    game = _worker["game"]
    mover = game.turn

    move = next(
        m
        for m in generate_all_legal_moves(game, mover)
        if _move_key(m) == key
    )

    game.search_stats = SearchStats()

    game.make_move(move)
    game.next_turn()

    position = search(game, depth)

    game.undo_move()

    return key, position, game.search_stats


# ---------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------

def _snapshot(game):
    """Pickled copy of the game without history, table or stats."""

    clone = copy.copy(game)
    clone.history = []
    clone.root_len = 0
    clone.tt = TranspositionTable()
    clone.search_stats = SearchStats()

    return pickle.dumps(clone)


class ParallelSearcher:

    def __init__(self, processes=None):
        if processes is None:
            try:
                processes = len(os.sched_getaffinity(0))
            except AttributeError:
                processes = os.cpu_count() or 1

        self.processes = max(1, processes)
        self._token = 0
        self._pool = multiprocessing.get_context("spawn").Pool(
            self.processes
        )

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def best_move(self, game, depth=None):
        """
        Same result as foursight.search.best_move(game):
            (move, score, player assessment, SearchStats)

        depth: plies searched below each root move. Default is what
        best_move() uses: rounds_to_depth(game, DEFAULT_SEARCH_ROUNDS).
        """

        if depth is None:
            depth = rounds_to_depth(game, DEFAULT_SEARCH_ROUNDS)

        perspective = game.turn

        moves = generate_all_legal_moves(game, perspective)

        if not moves:
            raise ValueError("the player to move has no legal moves")

        order_moves(game, moves, thorough=True)

        self._token += 1
        payload = _snapshot(game)

        tasks = [
            (self._token, payload, _move_key(m), depth) for m in moves
        ]

        results = {
            key: (position, stats)
            for key, position, stats in self._pool.imap_unordered(
                _search_root_move, tasks
            )
        }

        # Same rule as best_move(): the first strictly best move in
        # move order wins, so ties resolve identically.
        best = None
        best_position = None

        for move in moves:
            position, _ = results[_move_key(move)]

            if (
                best_position is None
                or position.players[perspective].total()
                > best_position.players[perspective].total()
            ):
                best, best_position = move, position

        stats = SearchStats()
        stats.search_rounds = DEFAULT_SEARCH_ROUNDS

        for _, worker_stats in results.values():
            stats.nodes += worker_stats.nodes
            stats.evaluations += worker_stats.evaluations
            stats.tt_hits += worker_stats.tt_hits
            stats.tt_stores += worker_stats.tt_stores
            stats.max_depth = max(stats.max_depth, worker_stats.max_depth)

        game.search_stats = stats

        return (
            best,
            best_position.players[perspective].total(),
            best_position.players[perspective],
            stats,
        )


# ---------------------------------------------------------------
# Iterative deepening on a clock, root moves spread over processes
# ---------------------------------------------------------------

TIMEOUT = "timeout"
PRUNED = "pruned"


def _score_task(task):
    """Worker: score one root move to `depth` plies, or give up at the
    deadline (wall-clock seconds since the epoch, comparable across
    processes)."""
    token, payload, key, depth, deadline_epoch, prune = task

    if _worker["token"] != token:
        game = pickle.loads(payload)
        game.board.hash = compute_hash(game)
        _worker["game"] = game
        _worker["token"] = token

    game = _worker["game"]

    if time.time() >= deadline_epoch:
        return key, TIMEOUT, 0

    mover = game.turn
    move = next(
        m for m in generate_all_legal_moves(game, mover)
        if _move_key(m) == key
    )

    game.search_stats = SearchStats()
    game.deadline = time.perf_counter() + (deadline_epoch - time.time())

    try:
        position = play_and_search(game, move, max(depth - 1, 0), prune)
        result = PRUNED if position is None else position.players[mover].total()
    except SearchTimeout:
        while game.history:             # put the board back
            game.undo_move()

        result = TIMEOUT
    finally:
        game.deadline = None

    return key, result, game.search_stats.nodes


class ClockedSearcher:
    """
    Scores the root moves of a position in several processes at once, for
    iterative deepening against the clock (see arena.SearchPlayer).

        searcher = ClockedSearcher()                 # starts the processes
        searcher.prepare(game)                       # once per move
        scores = searcher.score_root(game, moves, depth, deadline_epoch)
        searcher.close()

    score_root returns the mover's score for each move (float("-inf") for
    one pruned as an obvious blunder) or raises SearchTimeout when the
    deadline passed before every move was scored; the late results are
    thrown away. Needs `if __name__ == "__main__":` in the calling script
    on Windows.
    """

    def __init__(self, processes=None):
        if processes is None:
            try:
                processes = len(os.sched_getaffinity(0))
            except AttributeError:
                processes = os.cpu_count() or 1

        self.processes = max(1, processes)
        self._token = 0
        self._payload = None
        self.nodes = 0
        self._pool = multiprocessing.get_context("spawn").Pool(
            self.processes
        )

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def prepare(self, game):
        """Send the position (and the search settings on `game`) once."""
        self._token += 1
        self._payload = _snapshot(game)
        self.nodes = 0

    def score_root(self, game, moves, depth, deadline_epoch):
        prune = game.prune_blunders and not is_in_check(
            game.board, game.turn
        )
        results = self._run(moves, depth, deadline_epoch, prune)

        if prune and all(r == PRUNED for r in results.values()):
            results = self._run(moves, depth, deadline_epoch, False)

        if any(r == TIMEOUT for r in results.values()):
            raise SearchTimeout

        return [
            float("-inf") if results[_move_key(m)] == PRUNED
            else results[_move_key(m)]
            for m in moves
        ]

    def _run(self, moves, depth, deadline_epoch, prune):
        tasks = [
            (self._token, self._payload, _move_key(m), depth,
             deadline_epoch, prune)
            for m in moves
        ]
        results = {}

        # Every task is collected, even after the deadline (they return
        # at once then): leftovers must not leak into the next search.
        for key, result, nodes in self._pool.imap_unordered(
            _score_task, tasks
        ):
            results[key] = result
            self.nodes += nodes

        return results
