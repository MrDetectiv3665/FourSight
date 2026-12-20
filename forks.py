"""
Forks: a move after which one opponent is sure to lose material.

The search at depth 1-2 cannot see a fork coming: the material is won three
or more plies after the forking move. "Putting pressure on two pieces" is
not a fork (each owner just moves his own piece), so this module only
counts what is *guaranteed*:

    After the move, the victim (one opponent) has some legal replies. For
    each reply, work out what the mover could still win by capturing
    ("sure gain", below) minus whatever the reply itself captures. The fork
    is worth the *least* of that over all replies: the victim's best
    defence.

What follows from that definition, without special cases:

  * Two pieces of the SAME colour are forked when no single reply saves
    both. Pieces of different colours never are: each owner has his own
    move, so the value is worked out per victim and a double attack on two
    colours is worth 0.
  * A check is the most forcing fork: the victim's replies are only the
    ones that answer the check, so almost nothing else can be saved. A
    check plus any attacked piece (a royal fork) is a fork even though only
    one piece is attacked.
  * A reply that gives check back to the mover is taken as saving
    everything (conservative: the fork is then not guaranteed).
  * A reply that takes the forking piece, or any piece it would otherwise
    lose, simply leaves nothing to win.

Players who move between the fork and the victim's reply are not played
out. Two things stand in for them: the forking piece must not be lost to
one of them, and a victim who is not the next to move counts for
FAR_WEIGHT of the gain (a guess, tunable with the `forkfar` spec token).

The "sure gain" of a piece is what the mover wins by taking it: its whole
value when nothing defends the square, else its value minus the cheapest
piece the mover would take it with (never with the king when defended).
"""

from foursight.pieces import Color, PieceType
from foursight.rules import (
    attackers_of,
    generate_all_legal_moves,
    is_in_check,
    is_square_attacked,
)

FORK_MIN = 2            # a fork must be sure to win at least this many points
FAR_WEIGHT = 0.5        # share of the gain when the victim is not next to move

_ORDER = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


def _value(game, piece):
    if piece.zombie or piece.type is PieceType.KING:
        return 0

    return game.capture_points.get(piece.type, 0)


def sure_gain(game, mover, piece):
    """Points `mover` wins by capturing `piece` where it stands (0 if it
    cannot do so profitably)."""
    board = game.board
    square = piece.square
    mine = attackers_of(board, square, mover)

    if not mine:
        return 0

    value = _value(game, piece)

    if not value:
        return 0

    defended = False

    for color in game.active_players:
        if color is mover:
            continue

        for other in attackers_of(board, square, color):
            if other is not piece:
                defended = True
                break

        if defended:
            break

    if not defended:
        return value

    costs = [_value(game, p) for p in mine if p.type is not PieceType.KING]

    if not costs:
        return 0

    return max(0, value - min(costs))


def _next_after(game, color):
    """The player who moves after `color` (seat order, active players)."""
    index = _ORDER.index(color)

    for step in range(1, 5):
        candidate = _ORDER[(index + step) % 4]

        if candidate in game.active_players:
            return candidate

    return color


def _targets(game, mover, victim):
    board = game.board
    found = []

    for piece in board.pieces_of_color(victim):
        if (piece.zombie or piece.type is PieceType.KING
                or not piece.is_active()):
            continue

        gain = sure_gain(game, mover, piece)

        if gain:
            found.append((gain, piece))

    return found


def targets_now(game, mover, victim):
    """ids of the victim's pieces the mover could win right now (the
    baseline: a fork has to bring a NEW piece under attack)."""
    return {id(p) for _g, p in _targets(game, mover, victim)}


def _gives_check(game, mover, victim):
    king = game.board.king_of(victim)

    return king is not None and is_square_attacked(
        game.board, king.square, mover)


def _forker_safe(game, mover, victim, piece):
    """Can the piece that moved be taken for profit by a player who moves
    before the victim does? (The victim's own reply is played out.)"""
    board = game.board
    square = piece.square
    value = _value(game, piece)
    cheapest = None

    for color in game.active_players:
        if color is mover or color is victim:
            continue

        for attacker in attackers_of(board, square, color):
            cost = _value(game, attacker)

            if cheapest is None or cost < cheapest:
                cheapest = cost

    if cheapest is None:
        return True

    guarded = any(p is not piece for p in attackers_of(board, square, mover))

    return guarded and cheapest >= value


def sure_fork(game, mover, victim, piece, before=None):
    """Points the mover is sure to win from `victim` after the move just made
    by `piece` (made on the board; the turn need not have been advanced).
    `before` (targets_now, from before the move) makes it count only forks
    that bring a new piece under attack. Returns (gain, gave_check)."""
    found = _targets(game, mover, victim)
    gains = [g for g, _p in found]

    if not gains:
        return 0, False

    if before is not None and all(id(p) in before for _g, p in found):
        return 0, False

    check = _gives_check(game, mover, victim)

    if len(gains) < 2 and not check:
        return 0, False

    if _next_after(game, mover) is not victim \
            and not _forker_safe(game, mover, victim, piece):
        return 0, False

    replies = generate_all_legal_moves(game, victim)

    if not replies:
        return 0, check             # mate or stalemate: scored elsewhere

    board = game.board
    worst = None

    for reply in replies:
        taken = _value(game, reply.captured_piece) \
            if reply.captured_piece is not None else 0
        game.make_move(reply)

        try:
            if _gives_check(game, victim, mover):
                left = 0            # a check back: the fork is not sure
            else:
                left = max((g for g, _p in _targets(game, mover, victim)),
                           default=0)
        finally:
            game.undo_move()

        net = left - taken

        if worst is None or net < worst:
            worst = net

            if worst < FORK_MIN:
                return 0, check

    return max(0, worst), check


def fork_gain(game, mover, move, far_weight=FAR_WEIGHT, before=None):
    """The weighted points `mover` is sure to win from some opponent after
    playing `move` (the move is made and undone here). `before` is
    {victim: targets_now(...)} for the position before the move."""
    game.make_move(move)

    try:
        piece = move.piece
        best = 0.0

        for victim in game.active_players:
            if victim is mover:
                continue

            gain, _check = sure_fork(
                game, mover, victim, piece,
                None if before is None else before.get(victim))

            if gain < FORK_MIN:
                continue

            weight = 1.0 if _next_after(game, mover) is victim else far_weight
            best = max(best, gain * weight)

        return best
    finally:
        game.undo_move()


def fork_danger(game, me, far_weight=FAR_WEIGHT):
    """The weighted points an opponent is sure to win from `me` with one
    move from the position as it stands (nobody else moves first). The
    opponent who moves just before `me` counts in full, the others
    far_weight."""
    best = 0.0

    for opponent in game.active_players:
        if opponent is me:
            continue

        weight = 1.0 if _next_after(game, opponent) is me else far_weight
        before = targets_now(game, opponent, me)

        for move in generate_all_legal_moves(game, opponent):
            game.make_move(move)

            try:
                if not _could_fork(game, opponent, me):
                    continue

                gain, _check = sure_fork(game, opponent, me, move.piece,
                                         before)
            finally:
                game.undo_move()

            if gain >= FORK_MIN:
                best = max(best, gain * weight)

    return best


def _could_fork(game, mover, victim):
    """Cheap gate before the replies are tried: the victim needs to be in
    check or have two pieces attacked."""
    if _gives_check(game, mover, victim):
        return True

    return len(_targets(game, mover, victim)) >= 2
