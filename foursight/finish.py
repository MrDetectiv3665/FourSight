"""
Finishing a won position for the one-move-lookahead style bots.

Those bots (foursight.styles, foursight.personalities) have no plan for an
ending in which they are the only one with pieces: they check and shuffle
until the move limit. When every opponent is down to a lone king and the
bot has a queen or rook, finish_move() hands the move to the mating search
of foursight.matesearch, which also knows when giving up the last rook ends
the game with the bot first.

    move = finish_move(self, match)       # a Move, or None
"""

from foursight.arena import SearchPlayer
from foursight.pieces import PieceType
from foursight.matesearch import lone_king_targets, mating_move

FINISH_SECONDS = 0.4
FINISH_DEPTH = 6


STALL_TURNS = 8          # own turns without a capture/pawn move/points change
STALL_LEAD = -999        # any standing (was 10: too rare, see arena notes)


def _stalled(bot, match):
    """True once nothing has happened (no points, no piece taken, no pawn
    move) for STALL_TURNS of the bot's own turns while it leads: the
    one-move-lookahead styles then just shuffle (arena 11, a Red rook
    walking the a-file for 25 rounds)."""
    game = match.game
    me = game.turn
    board = game.board
    key = (sum(match.points.values()), len(list(board.pieces())),
           tuple(sorted(p.square for p in board.pieces()
                        if p.type is PieceType.PAWN)))

    if getattr(bot, "_stall_key", None) == key:
        bot._stall_turns = getattr(bot, "_stall_turns", 0) + 1
    else:
        bot._stall_key, bot._stall_turns = key, 0

    others = [match.points[c] for c in game.active_players if c != me]

    return (bot._stall_turns >= STALL_TURNS and others
            and match.points[me] - max(others) >= STALL_LEAD)


def stall_move(bot, match, clock_info):
    """The search engine's move when the bot has been shuffling in a won
    position, else None."""
    if not _stalled(bot, match):
        return None

    helper = getattr(bot, "_stall_helper", None)

    if helper is None:
        helper = bot._stall_helper = SearchPlayer(
            2, evaluator="placement", qdepth=2, timed=True, movetime=0.5,
            quick_q=True)

    decision = helper.choose(match, clock_info)
    action = decision.action

    return None if isinstance(action, str) else action


def finish_move(bot, match):
    """
    The move that goes for mate (or ends the game while first) if the
    position calls for it, else None. `bot` keeps the plan between calls
    (the king it is hunting) in `bot._hunted`.
    """
    game = match.game
    me = game.turn

    if lone_king_targets(game, me, promoting=True) is None:
        return None

    helper = getattr(bot, "_finisher", None)

    if helper is None:
        helper = bot._finisher = SearchPlayer(1, evaluator="placement",
                                              mate_seconds=0)

    helper._prepare(match)
    found = mating_move(game, me, FINISH_SECONDS, FINISH_DEPTH,
                        prefer=getattr(bot, "_hunted", None), promoting=True)

    if found is None:
        return None

    bot._hunted = mating_move.target

    return found[0]
