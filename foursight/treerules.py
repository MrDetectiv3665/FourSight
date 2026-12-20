"""
Rules the search tree sees besides captures (used when
game.rules_in_search is True and the evaluation is the placement one):

  claim-win      two players left and the mover leads everyone by
                 claim_win_lead: the mover may end the game, and the
                 other player gets live_king_points.
  repetition     a position (same side to move) reaching the third
                 occurrence, counting the positions already played, is a
                 draw: every player still in gets draw_points.
  50-move rule   counted in turns of the colour that last captured, moved
                 a pawn or mated (see Match._end_slot).
  walking kings  the king of a player who resigned or flagged moves at
                 random. In the tree it is a chance node: the value is
                 the average over its legal moves. A walking king that has
                 no move is stalemated (pool split between the active
                 players) or checkmated (nothing).

All the game-level settings live on Game (set by arena.SearchPlayer from
the Match): rep_counts, rep_limit, anchor, anchor_count,
no_progress_limit, claim_lead, live_king_points, walking,
walking_kings_move, walking_stalemate_pool.
"""

import math

from foursight.evaluation import PositionEvaluation
from foursight.move import Move
from foursight.pieces import Color, PieceType
from foursight.placement import PlacementAssessment, evaluate_placement
from foursight.rules import adjacent_squares, is_in_check
from foursight.zobrist import xor_turn

TURN_ORDER = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


def uses_rules(game):
    return game.rules_in_search and game.evaluator == "placement"


# ---------------------------------------------------------------
# Game-over positions
# ---------------------------------------------------------------

def exact_places(points):
    """Place of each colour by points (1 = first); ties share the average."""
    order = sorted(points, key=lambda c: -points[c])
    places = {}
    i = 0

    while i < len(order):
        j = i

        while j < len(order) and points[order[j]] == points[order[i]]:
            j += 1

        for color in order[i:j]:
            places[color] = (i + 1 + j) / 2

        i = j

    return places


def final_position(game, extra_points):
    """
    The game ends here. Nothing is left to play for, so the places are the
    exact ones from the points (everyone counts, eliminated players too),
    not the soft expected places of a position still being played.
    """
    totals = {
        c: game.points[c] + extra_points.get(c, 0) for c in Color
    }
    places = exact_places(totals)

    return PositionEvaluation({
        color: PlacementAssessment(
            points=totals[color], strength=float(totals[color]),
            expected_place=places[color],
        )
        for color in game.active_players
    })


def draw_position(game):
    return final_position(
        game, {c: game.draw_points for c in game.active_players}
    )


def claim_position(game):
    """The position after the player to move claims the win, or None."""
    if len(game.active_players) != 2 or game.turn not in game.active_players:
        return None

    mover = game.turn

    if (
        getattr(game, "no_claim", False)
        and game.root_color is not None and mover is not game.root_color
    ):
        return None
    lead = game.points[mover] - max(
        game.points[c] for c in Color if c != mover
    )

    if lead < game.claim_lead:
        return None

    other = [c for c in game.active_players if c != mover][0]

    return final_position(game, {other: game.live_king_points})


# ---------------------------------------------------------------
# 50-move counter (turn slots of the anchor colour)
# ---------------------------------------------------------------

def step_counters(game, move):
    """Update the counter for `move` (already made). Returns the old state."""
    saved = (game.anchor, game.anchor_count)
    mover = move.piece.color

    captured = move.captured_piece

    # (a pawn that promotes has just become a queen: it still moved a pawn)
    if (
        (captured is not None and not captured.zombie)
        or move.piece.type is PieceType.PAWN
        or move.promotion is not None
    ):
        game.anchor, game.anchor_count = mover, 0
    elif mover is game.anchor:
        game.anchor_count += 1

    return saved


def restore_counters(game, saved):
    game.anchor, game.anchor_count = saved


def no_progress(game):
    return bool(
        game.no_progress_limit
        and game.anchor is not None
        and game.anchor_count >= game.no_progress_limit
    )


# ---------------------------------------------------------------
# Repetition
# ---------------------------------------------------------------

def repetition_key(game, hash_value):
    return (hash_value, tuple(game.active_players), tuple(game.walking))


# ---------------------------------------------------------------
# Walking kings
# ---------------------------------------------------------------

def walking_king_moves(game, color):
    """
    Legal moves of a walking king: one step onto an empty square, any
    dead piece or any live piece, never onto a square a live piece
    attacks. No castling.
    """
    board = game.board
    king = board.king_of(color)

    if king is None:
        return []

    moves = []

    for square in adjacent_squares(board, king.square):
        if not board.is_playable_square(square):
            continue

        move = Move(king.square, square, king,
                    captured_piece=board.piece_at(square))

        game.make_move(move)
        safe = not is_in_check(board, color)
        game.undo_move()

        if safe:
            moves.append(move)

    return moves


class Mean:
    """An assessment that is the average of several."""

    def __init__(self, value):
        self.value = value

    def total(self):
        return self.value


def average(positions):
    """PositionEvaluation whose totals are the means of `positions`."""
    if len(positions) == 1:
        return positions[0]

    return PositionEvaluation({
        color: Mean(sum(p.players[color].total() for p in positions)
                    / len(positions))
        for color in positions[0].players
    })


def walkers_between(game, previous, new):
    """Walking kings whose turn comes after `previous` and before `new`."""
    if not game.walking:
        return []

    order = TURN_ORDER
    i = order.index(previous)
    out = []

    for step in range(1, len(order) + 1):
        color = order[(i + step) % len(order)]

        if color == new and color in game.active_players:
            break

        if color in game.walking:
            out.append(color)

    return out


def after_move(game, previous, below):
    """
    The value of the position below the move just made by `previous`
    (game.turn already moved on): `below()` evaluates it. Walking kings
    that move in between do so first, as a chance node.
    """
    walkers = walkers_between(game, previous, game.turn) \
        if game.walking_kings_move else []

    if not walkers:
        return below()

    return _walk(game, walkers, below)


def _set_turn(game, color):
    game.board.hash = xor_turn(game.board.hash, game.turn)
    game.turn = color
    game.board.hash = xor_turn(game.board.hash, game.turn)


def _walk(game, queue, below):
    walker, rest = queue[0], queue[1:]
    target = game.turn
    target_hash = game.board.hash

    def go_on():
        # Continue with the next walker, or with the real next mover.
        if rest:
            return _walk(game, rest, below)

        return below()

    moves = walking_king_moves_as(game, walker)

    if not moves:
        return _walker_out(game, walker, go_on, target, target_hash)

    values = []

    for move in moves:
        _set_turn(game, walker)
        game.make_move(move)

        # A walking king scores nothing.
        record = game.history[-1]
        game.points[walker] -= record.points_gained
        record.points_gained = 0

        _set_turn(game, target)
        values.append(go_on())
        _set_turn(game, walker)
        game.undo_move()
        _set_turn(game, target)

    assert game.turn == target and game.board.hash == target_hash

    return average(values)


def walking_king_moves_as(game, walker):
    saved_turn = game.turn
    moves = walking_king_moves(game, walker)
    game.turn = saved_turn

    return moves


def _walker_out(game, walker, go_on, target, target_hash):
    """A walking king with no move: stalemated (pool) or mated (nothing)."""
    bonus = {}

    if not is_in_check(game.board, walker):
        active = list(game.active_players)
        each = math.ceil(game.walking_stalemate_pool / len(active))
        bonus = {c: each for c in active}

    for color, points in bonus.items():
        game.points[color] += points

    game.walking = [c for c in game.walking if c != walker]

    try:
        return go_on()
    finally:
        game.walking.append(walker)

        for color, points in bonus.items():
            game.points[color] -= points
