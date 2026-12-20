"""
Quiet-move mate threats: "after this move, how many replies of the next
player still lose to a forced mate?"

`matenet` only starts from a check. A quiet move that builds the net (a
queen to a square where it takes away the king's last flight, a rook that
threatens mate in one) is invisible to it. Here the move may be anything:
after it, each legal reply of the next player (`target`) is tried, and a
reply is "lost" when I then have a forcing mate (checks only, at most `k`
of my moves; the other opponents pass, as in matenet). `share` is the
fraction of replies that are lost. A move with a high share is a real
threat; the target has to find one of the few good defences.

The other two opponents are not modelled, so the share is an upper bound;
the caller discounts it. Cost is bounded by a node budget; a move that runs
out of budget reports None.
"""

from foursight.rules import generate_all_legal_moves
from foursight import matenet as mn

K = 2
NODE_BUDGET = 12000


def next_target(game, me):
    return mn.next_player(game, me)


def threat_share(game, me, move, target, k=K, budget=NODE_BUDGET):
    """Fraction of `target`'s replies after `move` that lose to a forcing
    mate by `me` within k moves, or None (budget, or target gone)."""
    counter = mn._Counter(budget)
    game.make_move(move)

    try:
        if target not in game.active_players:
            return None

        replies = generate_all_legal_moves(game, target)

        if not replies:
            return None

        lost = 0

        try:
            for reply in replies:
                counter.tick()
                game.make_move(reply)

                try:
                    if mn._mate(game, me, target, k, counter) is not None:
                        lost += 1
                finally:
                    game.undo_move()
        except mn._Budget:
            return None

        return lost / len(replies)
    finally:
        game.undo_move()
