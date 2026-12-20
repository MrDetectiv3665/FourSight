"""
Obvious blunders, for pruning the search.

A move is an obvious blunder when it puts a piece where it is simply lost
(an opponent can take it for more than it costs them) and gets nothing
for it:

    - it captures nothing worth the loss,
    - the piece was not already lost where it stood,
    - it gives no check,
    - it does not attack a piece worth at least what is being given away.

Sacrifices that buy something (a check, a real threat, a capture) are
never pruned: sacrificing is the practical way to take points. Moves are
judged statically (one exchange on the square), so this is a filter for
the clear mistakes only. Moves out of check, castling, promotions and king
moves are never pruned, and losses under game.prune_min_loss points are
ignored (a pawn is not worth the work).

Used by search() when game.prune_blunders is True.
"""

from foursight.attacks import _lines, attacked_squares
from foursight.movegen import BISHOP_DIRECTIONS, ROOK_DIRECTIONS
from foursight.pieces import Color, PieceType
from foursight.rules import (
    _find_pins,
    attacked_by_any, attackers_of,
    generate_all_legal_moves,
    generate_moves,
    generate_legal_moves,
    has_legal_move,
    is_in_check,
    is_square_attacked,
)


# A check only excuses a loss up to this many points: it is a forcing move
# worth a point or so, not payment for a queen.
CHECK_EXCUSE = 3


def gives_checkmate(game, mover):
    """Has the move just made by `mover` left an opponent checkmated? The
    check may come from any player's piece (the mover took away the last
    escape of a king another player attacks: Bf14-l8#)."""
    board = game.board

    for color in game.active_players:
        if color == mover:
            continue

        king = board.king_of(color)

        if (
            king is not None and is_in_check(board, color)
            and not has_legal_move(game, color)
        ):
            return True

    return False


def _points(game, piece):
    return game.capture_points.get(piece.type, 0)


def exchange_loss(game, square, piece, mover):
    """
    Points `mover` is expected to lose if `piece`, standing on `square`,
    is taken: all of it when nothing defends the square, otherwise what
    the cheapest attacker wins beyond what it costs. 0 if not attacked.
    """
    if game.legal_exchange:
        return _exchange_loss_legal(game, square, piece, mover)

    board = game.board
    cheapest = None

    for color in game.active_players:
        if color == mover:
            continue

        for attacker in attackers_of(board, square, color):
            value = _points(game, attacker)

            if cheapest is None or value < cheapest:
                cheapest = value

    if cheapest is None:
        return 0

    # (the piece itself does not defend the square it is standing on or
    # has just left)
    if not [p for p in attackers_of(board, square, mover) if p is not piece]:
        return _points(game, piece)

    return max(0, _points(game, piece) - cheapest)


def _resolves_check(game, piece, square, color):
    """Would `piece` (of `color`, whose king is in check) taking on
    `square` leave the king safe? (a make/undo of the capture; a piece
    with no move there, an empty square it cannot enter, counts as able)"""
    for move in generate_moves(game.board, piece):
        if move.to_square == square:
            game.make_move(move)

            try:
                return not is_in_check(game.board, color)
            finally:
                game.undo_move()

    return True


def _capturers(game, square, color, victim, defending, n_opp=0):
    """The pieces of `color` that could LEGALLY take on `square` (the
    piece `victim` stands there). attackers_of counts attack, not
    legality: a pinned piece cannot leave its line, a side in check can
    only take if that ends the check, and a king cannot take a square
    anything else attacks. `defending`: the pieces answering a capture of
    `victim` (a king recaptures only against a single attacker, n_opp; a
    defender whose side is in check now still counts, since the check may
    be over by the time the recapture is due)."""
    board = game.board
    found = attackers_of(board, square, color)

    if not found:
        return found

    king = board.king_of(color)

    if king is None:
        return [p for p in found if p is not victim]

    out = []
    in_check = None
    pins = None

    for p in found:
        if p is victim:
            continue

        if p.type is PieceType.KING:
            if defending:
                if n_opp <= 1:
                    out.append(p)
            elif not any(
                q is not victim
                for c in game.active_players if c != color
                for q in attackers_of(board, square, c)
            ):
                out.append(p)

            continue

        if in_check is None:
            in_check = is_in_check(board, color)

        if in_check and not defending:
            if _resolves_check(game, p, square, color):
                out.append(p)

            continue

        if pins is None:
            pins = _find_pins(board, king, color)

        allowed = pins.get(p.square)

        if allowed is None or square in allowed:
            out.append(p)

    return out


def _exchange_loss_legal(game, square, piece, mover):
    """exchange_loss counting only captures that are legal (spec `legalx`)."""
    cheapest = None
    n_opp = 0

    for color in game.active_players:
        if color == mover:
            continue

        for attacker in _capturers(game, square, color, piece, False):
            n_opp += 1
            value = _points(game, attacker)

            if cheapest is None or value < cheapest:
                cheapest = value

    if cheapest is None:
        return 0

    if not _capturers(game, square, mover, piece, True, n_opp):
        return _points(game, piece)

    return max(0, _points(game, piece) - cheapest)


def exposed_loss(game, color):
    """The most `color` would lose to one capture right now: the largest
    exchange_loss over its pieces (kings and dead pieces do not count)."""
    board = game.board
    worst = 0

    for piece in list(board._pieces.values()):
        if (
            piece.color is not color or piece.zombie
            or piece.type is PieceType.KING
        ):
            continue

        loss = exchange_loss(game, piece.square, piece, color)

        if loss > worst:
            worst = loss

    return worst


def _had_safe_flight(game, move):
    """Could the piece that made `move` (just made; undone and remade here)
    have gone to a square where it is not lost?"""
    piece = move.piece
    mover = piece.color
    opponents = [c for c in game.active_players if c != mover]
    game.undo_move()
    safe = False

    try:
        for flight in list(generate_legal_moves(game, piece)):
            if flight.to_square == move.to_square:
                continue

            game.make_move(flight)

            try:
                if exchange_loss(game, flight.to_square, piece,
                                 mover) < game.prune_min_loss:
                    safe = True
            finally:
                game.undo_move()

            if safe:
                break
    finally:
        game.make_move(move)

    return safe


def is_obvious_blunder(game, move):
    """Judge `move`, which has just been made on game.board."""
    piece = move.piece
    board = game.board
    mover = piece.color

    if (
        piece.type is PieceType.KING or move.is_castle
        or move.promotion is not None
    ):
        return False

    square = piece.square
    taken = move.captured_piece

    if (
        taken is not None and taken.type is PieceType.KING
        and not taken.zombie
    ):
        return False                    # taking a king is a checkmate

    if not attacked_by_any(
        board, square, [c for c in game.active_players if c != mover]
    ):
        return False                    # nobody can take it: the usual case

    victim = move.captured_piece
    gain = _points(game, victim) if victim is not None and not victim.zombie \
        else 0
    loss = exchange_loss(game, square, piece, mover)
    net = loss - gain

    if net < game.prune_min_loss:
        return False

    if gives_checkmate(game, mover):
        return False                    # 20 points for the mate (Bf14-l8#)

    # Already lost where it stood: running to another bad square gives up
    # nothing new -- but only if it had nowhere safe to run (Qe4xj4 instead
    # of Qe4-a8 gave the queen away for a pawn).
    if (
        exchange_loss(game, move.from_square, piece, mover) >= loss
        and not _had_safe_flight(game, move)
    ):
        return False

    for color in game.active_players:
        if color == mover:
            continue

        king = board.king_of(color)

        if (
            net <= CHECK_EXCUSE and king is not None
            and is_square_attacked(board, king.square, mover)
        ):
            return False                # a small price for a forcing check

    # (A player who can simply take our piece answers any threat to their
    # own pieces by doing so: the threat buys nothing.)
    taker_colors = {
        c for c in game.active_players
        if c != mover and (
            _capturers(game, square, c, piece, False) if game.legal_exchange
            else attackers_of(board, square, c)
        )
    }

    for target in attacked_squares(board, piece):
        other = board.piece_at(target)

        if (
            other is not None and not other.zombie and other.color != mover
            and other.color not in taker_colors
            and other.type is not PieceType.KING
            and _points(game, other) >= net
            and exchange_loss(game, target, other, other.color) >= net
        ):
            return False                # it really threatens to win it back

    if _uncovers_attack(game, move, net):
        return False                    # a discovered attack: look deeper

    return True


def _between(board, a, b, c):
    """Is square c strictly between squares a and b on one line (a row,
    a column or a diagonal)?"""
    ar, ac = board._name_to_coords(a)
    br, bc = board._name_to_coords(b)
    cr, cc = board._name_to_coords(c)
    dr, dc = br - ar, bc - ac

    if dr and dc and abs(dr) != abs(dc):
        return False

    if (cr - ar) * dc != (cc - ac) * dr:
        return False                    # not on the line a-b

    steps = max(abs(dr), abs(dc))
    sr = (dr > 0) - (dr < 0)
    sc = (dc > 0) - (dc < 0)

    return any(
        (ar + i * sr, ac + i * sc) == (cr, cc) for i in range(1, steps)
    )


def _uncovers_attack(game, move, net):
    """Did leaving move.from_square open a line from another piece of the
    mover to an opponent's piece (a knight or better) that is worth at
    least `net` and would be lost? Then the move is not an obvious blunder
    whatever the exchange on its own square says (the search may find the
    price worth it, or not)."""
    board = game.board
    mover = move.piece.color

    for attacker in board.pieces_of_color(mover):
        if (
            attacker is move.piece or attacker.zombie
            or attacker.type not in _SLIDERS
        ):
            continue

        for target in attacked_squares(board, attacker):
            other = board.piece_at(target)

            if (
                other is None or other.zombie or other.color == mover
                or other.type is PieceType.KING
                or other.type is PieceType.PAWN
                or _points(game, other) < max(net, 3)
                or not _between(board, attacker.square, target,
                                move.from_square)
            ):
                continue

            if exchange_loss(game, target, other, other.color) >= net:
                return True

    return False


_SLIDERS = (PieceType.BISHOP, PieceType.ROOK, PieceType.QUEEN,
            PieceType.DENOTED_QUEEN)


def _new_hanging_loss(game, move, worst):
    """Recompute the worst loss ignoring pieces (by square) that were
    already attacked before `move` (just made; undone and remade here, which
    only happens when the move was about to be vetoed)."""
    piece = move.piece
    mover = piece.color
    opponents = [c for c in game.active_players if c != mover]
    game.undo_move()
    try:
        before = {
            other.square
            for other in game.board.pieces_of_color(mover)
            if other is not piece and not other.zombie
            and other.type is not PieceType.KING
            and other.type is not PieceType.PAWN
            and any(is_square_attacked(game.board, other.square, c)
                    for c in opponents)
        }
    finally:
        game.make_move(move)

    if not before:
        return worst

    board = game.board
    new_worst = 0

    for other in board.pieces_of_color(mover):
        if (
            other is piece or other.zombie or other.square in before
            or other.type is PieceType.KING or other.type is PieceType.PAWN
        ):
            continue

        if any(is_square_attacked(board, other.square, c) for c in opponents):
            new_worst = max(new_worst, exchange_loss(game, other.square,
                                                     other, mover))

    return new_worst


def leaves_piece_hanging(game, move, new_only=False):
    """
    Judge `move`, which has just been made: does it leave another piece of
    the mover (a knight or better) en prise, to be lost for nothing? Only a
    capture worth at least the loss or a check makes up for that. (When nothing else works, the caller falls
    back to all moves, so a piece that cannot be saved does not matter.)
    """
    piece = move.piece
    board = game.board
    mover = piece.color
    opponents = [c for c in game.active_players if c != mover]
    worst = 0

    for other in board.pieces_of_color(mover):
        if (
            other is piece or other.zombie
            or other.type is PieceType.KING or other.type is PieceType.PAWN
        ):
            continue

        if not attacked_by_any(board, other.square, opponents):
            continue

        worst = max(worst, exchange_loss(game, other.square, other, mover))

    if worst < game.prune_min_loss:
        return False

    # new_only: a piece already en prise before the move is not this move's
    # doing, so judge only what the move newly exposes (the search uses this).
    if new_only:
        worst = _new_hanging_loss(game, move, worst)

    if worst < game.prune_min_loss:
        return False

    victim = move.captured_piece

    if victim is not None and not victim.zombie and _points(game, victim) >= worst:
        return False

    for color in opponents:
        king = board.king_of(color)

        if (
            worst <= CHECK_EXCUSE and king is not None
            and is_square_attacked(board, king.square, mover)
        ):
            return False                # a small price for a forcing check

    # (A threat is not a compensation: the piece threatened can just move.)

    return True


def mated_in_one(game, move):
    """
    Judge `move`, which has just been made: can an opponent reply with a
    move that checkmates the mover? (Checkmate counts when the mating move
    is played, whoever's turn comes first, so every opponent is tried.)
    """
    mover = move.piece.color

    for color in game.active_players:
        if color == mover:
            continue

        for reply in generate_all_legal_moves(game, color):
            game.make_move(reply)

            try:
                if (
                    is_in_check(game.board, mover)
                    and not has_legal_move(game, mover)
                ):
                    return True
            finally:
                game.undo_move()

    return False


COOP_MIN_COMPENSATION = 3       # points the setter must gain for the plan
COOP_DANGER_MARGIN = 10         # lead that makes the mover worth any price


def _after_in_turn_order(game, color):
    order = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)
    start = order.index(color)
    rotated = order[start + 1:] + order[:start]

    return [c for c in rotated if c in game.active_players]


def _setter_compensated(game, setter, check_move, finisher_move):
    """Does the player who set up a mate gain something for it besides the
    mate points (which go to whoever makes the final move)? A capture on the
    checking move, or the chance to take the finisher's moved piece."""
    taken = check_move.captured_piece

    if (
        taken is not None and not taken.zombie
        and _points(game, taken) >= COOP_MIN_COMPENSATION
    ):
        return True

    target = finisher_move.to_square

    for reply in generate_all_legal_moves(game, setter):
        victim = reply.captured_piece

        if (
            reply.to_square == target and victim is not None
            and not victim.zombie
            and _points(game, victim) >= COOP_MIN_COMPENSATION
        ):
            return True

    return False


def coop_mate_threat(game, move):
    """
    Judge `move`, which has just been made: can two opponents mate the
    mover together -- one checks, a later one (whose turn comes before the
    mover's) makes the move after which the king has no escape? Only a
    plan someone would play counts: the player setting it up must gain
    something (a capture on the check, or the finisher's piece to take), or
    the mover must be dangerous (leading by COOP_DANGER_MARGIN points or
    more), in which case the others will pay for it. A mate one opponent
    makes alone always counts.
    """
    mover = move.piece.color
    board = game.board
    order = _after_in_turn_order(game, mover)
    others = [game.points.get(c, 0) for c in order]
    dangerous = (
        game.points.get(mover, 0) - (max(others) if others else 0)
        >= COOP_DANGER_MARGIN
    )

    for index, setter in enumerate(order):
        helpers = order[index + 1:]

        for check_move in generate_all_legal_moves(game, setter):
            game.make_move(check_move)

            try:
                if not is_in_check(board, mover):
                    continue

                if not has_legal_move(game, mover):
                    return True

                for helper in helpers:
                    for finish in generate_all_legal_moves(game, helper):
                        game.make_move(finish)

                        try:
                            if (
                                is_in_check(board, mover)
                                and not has_legal_move(game, mover)
                                and (
                                    dangerous
                                    or _setter_compensated(
                                        game, setter, check_move, finish
                                    )
                                )
                            ):
                                return True
                        finally:
                            game.undo_move()
            finally:
                game.undo_move()

    return False


def discovered_threats(game, color):
    """The (slider square, blocker square) pairs where an opponent's
    bishop, rook or queen looks at `color`'s king through exactly one
    piece, and that piece is the opponent's own: moving it gives a
    discovered check."""
    board = game.board
    king = board.king_of(color)

    if king is None:
        return frozenset()

    row, col = board._name_to_coords(king.square)
    found = set()

    for directions, kinds in ((ROOK_DIRECTIONS, _ROOKISH),
                              (BISHOP_DIRECTIONS, _BISHOPISH)):
        for line in _lines(board, row, col, directions):
            blocker = None

            for name in line:
                piece = board.piece_at(name)

                if piece is None:
                    continue

                if blocker is None:
                    blocker = piece
                    continue

                if (
                    piece.color != color and not piece.zombie
                    and piece.type in kinds
                    and blocker.color == piece.color
                    and not blocker.zombie
                ):
                    found.add((piece.square, blocker.square))

                break

    return frozenset(found)


_ROOKISH = (PieceType.ROOK, PieceType.QUEEN, PieceType.DENOTED_QUEEN)
_BISHOPISH = (PieceType.BISHOP, PieceType.QUEEN, PieceType.DENOTED_QUEEN)


def opens_discovered_check(game, move, before):
    """`move` has just been made: did it create a discovered-check
    threat against the mover's own king (one that `before`, the
    discovered_threats of the position before the move, did not have)?
    The classic case: a piece that stood in front of the king beside an
    opponent's piece leaves, and the opponent's piece moves with check,
    winning a tempo and more when others can capture before the mover
    answers."""
    return bool(
        discovered_threats(game, move.piece.color) - before
    )


def is_unsafe(game, move, before=None):
    """An obvious blunder, a move that allows a checkmate in one, or (when
    `before` is given) one that opens a discovered check on its own king."""
    if before is not None and opens_discovered_check(game, move, before):
        return True

    return (
        is_obvious_blunder(game, move) or leaves_piece_hanging(game, move)
        or mated_in_one(game, move)
    )
