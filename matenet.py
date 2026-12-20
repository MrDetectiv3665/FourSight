"""
Mating nets: "if I had several moves in a row, could I checkmate the king of
the player who moves right after me, and could anyone stop it?"

Model. Only checks (a net of quiet moves needs a different search). My move
gives check to `target`, who is the next player to move, so the answer is
forced (nobody can step in before it); the target tries every legal reply;
the other opponents are NOT modelled in the search (they pass), which is the
free-move assumption. A line is a net of length k when every reply of the
target runs into a mate by me within k-1 further checks.

Practicality. Between two of my moves the target replies and the two other
opponents move for real, so a net found with passing opponents often does
not exist. `robustness` measures that directly: after my first move, for each
reply of the target, each single legal move of each other opponent (one at a
time, the other passing) is tried; it survives when I still have a net of
length k-1, and does not when the opponent breaks it (a block, a capture,
a check on my king) or steals it (the move itself checkmates the target, so
the points are theirs). The fraction that survive is a LOWER bound on how
often the plan works, since the two others may also move together.

Cost is bounded by a node budget (one node = one make_move); a search that
runs out reports no net.
"""

import random

from foursight.rules import generate_all_legal_moves, is_in_check
from foursight.search import mated_by_last_move

MAX_K = 4
NODE_BUDGET = 6000
TRIALS = 60


class _Budget(Exception):
    pass


class _Counter:
    def __init__(self, limit):
        self.limit = limit
        self.nodes = 0

    def tick(self):
        self.nodes += 1

        if self.nodes > self.limit:
            raise _Budget


def _checks(game, me, target, counter):
    """[(replies, move)] for each legal move of `me` that checks `target`,
    fewest replies first. The move is left unmade."""
    out = []

    for move in generate_all_legal_moves(game, me):
        counter.tick()
        game.make_move(move)

        try:
            if target not in game.active_players:
                continue

            if is_in_check(game.board, target):
                out.append((len(generate_all_legal_moves(game, target)), move))
        finally:
            game.undo_move()

    out.sort(key=lambda item: item[0])

    return out


def _mate(game, me, target, k, counter):
    """A line [my move, ...] that mates `target` within k of my moves when
    every reply of the target is answered, or None."""
    for replies, move in _checks(game, me, target, counter):
        counter.tick()
        game.make_move(move)

        try:
            if target in mated_by_last_move(game, me):
                return [move]

            if k <= 1 or replies == 0:
                continue

            line = None
            ok = True

            for reply in generate_all_legal_moves(game, target):
                counter.tick()
                game.make_move(reply)

                try:
                    sub = _mate(game, me, target, k - 1, counter)
                finally:
                    game.undo_move()

                if sub is None:
                    ok = False
                    break

                if line is None:
                    line = sub

            if ok and line is not None:
                return [move] + line
        finally:
            game.undo_move()

    return None


def next_player(game, me):
    order = list(game.active_players)

    if me not in order:
        return None

    return order[(order.index(me) + 1) % len(order)] if len(order) > 1 else None


def find_nets(game, me, max_k=MAX_K, budget=NODE_BUDGET):
    """[(first move, k, target)] for every root move that starts a forcing
    mate of the next player in k <= max_k of my moves (k >= 2: a mate in
    one is the search's own business). Iterative in k, so the shortest net
    of each first move is reported."""
    target = next_player(game, me)
    found = []

    if target is None or len(game.active_players) < 3 or game.turn is not me:
        return found

    counter = _Counter(budget)

    try:
        for k in range(2, max_k + 1):
            for replies, move in _checks(game, me, target, counter):
                if any(move.from_square == m.from_square and move.to_square == m.to_square
                       for m, _, _ in found):
                    continue

                counter.tick()
                game.make_move(move)

                try:
                    if target in mated_by_last_move(game, me):
                        continue

                    if replies == 0:
                        continue

                    ok = True

                    for reply in generate_all_legal_moves(game, target):
                        counter.tick()
                        game.make_move(reply)

                        try:
                            sub = _mate(game, me, target, k - 1, counter)
                        finally:
                            game.undo_move()

                        if sub is None:
                            ok = False
                            break

                    if ok:
                        found.append((move, k, target))
                finally:
                    game.undo_move()
    except _Budget:
        pass

    return found


def robustness(game, me, move, k, target, budget=NODE_BUDGET, trials=TRIALS,
               seed=1):
    """Share of tried interferences after `move` (made here) that leave a
    net of length k-1: for each target reply, one legal move of each other
    opponent in turn (at most `trials` of them, sampled). None if the budget
    ran out before any trial finished."""
    others = [c for c in game.active_players if c is not me and c is not target]
    rng = random.Random(seed)
    counter = _Counter(budget)
    alive = tried = 0
    game.make_move(move)

    try:
        pairs = []

        for reply in generate_all_legal_moves(game, target):
            for other in others:
                for theirs in generate_all_legal_moves(game, other):
                    pairs.append((reply, other, theirs))

            pairs.append((reply, None, None))

        rng.shuffle(pairs)

        for reply, other, theirs in pairs[:trials]:
            try:
                counter.tick()
                game.make_move(reply)
                made = 1

                try:
                    if other is not None:
                        counter.tick()
                        game.make_move(theirs)
                        made = 2

                        if target in mated_by_last_move(game, other):
                            tried += 1      # stolen: the points are theirs
                            continue

                    if k - 1 >= 1:
                        if me in game.active_players and _mate_ok(
                                game, me, target, k - 1, counter):
                            alive += 1

                    tried += 1
                finally:
                    for _ in range(made):
                        game.undo_move()
            except _Budget:
                break
    finally:
        game.undo_move()

    return alive / tried if tried else None


def _mate_ok(game, me, target, k, counter):
    if target not in game.active_players:
        return False

    # a mate in one, or a net of length k
    return _mate(game, me, target, k, counter) is not None
