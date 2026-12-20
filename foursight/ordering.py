"""
Tiered move ordering for the search.

Moves are put in this order (each tier ahead of everything below it):

    1. checkmate: the move leaves an opponent's king attacked with no
       legal move (counted at once, whoever moves in between)
    2. captures of live pieces, free ones first. A capture that loses
       the piece for less than it wins is still looked at; one that just
       throws the piece away (see foursight.blunders) is moved to the
       end of the list
    3. checks (more kings in check first)
    4. promotions
    5. attacks: the moved piece now attacks an opponent piece that is
       undefended or worth more than itself
    6. escapes: a piece that was lost where it stood is moved to safety
    7. improvements: centralising, more squares seen (queens, bishops,
       rooks), castling; moving the king without need ranks last
    8. everything else; blunders (a piece hung for nothing)

Inside a tier the order is by value (most valuable victim, biggest
threat...), and ties by squares, so the order is the same in every
process.

The search uses it at every node when game.tiered_ordering is True, and
with game.beam = N only the first N moves of each node are searched.
"""

from foursight.attacks import (
    KNIGHT_OFFSETS, _lines, attacked_squares,
)
from foursight.movegen import (
    BISHOP_DIRECTIONS, PAWN_CAPTURES, QUEEN_DIRECTIONS, ROOK_DIRECTIONS,
)
from foursight.blunders import exchange_loss, is_obvious_blunder
from foursight.pieces import PieceType
from foursight.rules import (
    attackers_of, has_attacker, has_legal_move, is_square_attacked,
)

# The tier bases are what makes the order (each is far apart from the next;
# the rest of the weights only order moves inside a tier).
MATE = 10_000_000
CAPTURE = 2_000_000
FREE_CAPTURE = 500_000
CHECK = 1_000_000
CHECK_PER_KING = 100_000
PROMOTION = 900_000
ATTACK = 500_000
ESCAPE = 400_000
DEVELOP = 10_000
DEAD_CAPTURE = 5_000
BLUNDER = -100_000

# How much each piece gains from moving towards the centre, and from
# seeing more squares. (tools/tune_ordering.py fits these.)
CENTRE_WEIGHT = {
    PieceType.PAWN: 1, PieceType.KNIGHT: 3, PieceType.BISHOP: 3,
    PieceType.ROOK: 1, PieceType.QUEEN: 2, PieceType.DENOTED_QUEEN: 2,
    PieceType.KING: -2,
}
MOBILITY_WEIGHT = {
    PieceType.BISHOP: 1.0, PieceType.QUEEN: 0.5, PieceType.ROOK: 0.5,
    PieceType.DENOTED_QUEEN: 0.5, PieceType.KNIGHT: 0.5,
}
CASTLE_BONUS = 8
KING_MOVE_PENALTY = 6

# Everything the tuner may change, in one place.
DEFAULT_WEIGHTS = {
    "tiers": {
        "capture": CAPTURE, "free_capture": FREE_CAPTURE, "check": CHECK,
        "check_per_king": CHECK_PER_KING, "promotion": PROMOTION,
        "attack": ATTACK, "escape": ESCAPE, "develop": DEVELOP,
        "dead_capture": DEAD_CAPTURE, "blunder": BLUNDER,
    },
    "centre": dict(CENTRE_WEIGHT),
    "mobility": dict(MOBILITY_WEIGHT),
    "castle": CASTLE_BONUS,
    "king_move": KING_MOVE_PENALTY,
    "threat_scale": 100,         # per point of the piece attacked
    "escape_scale": 100,         # per point of the loss escaped
    "capture_gain_scale": 1100,  # per point of the victim
    "capture_piece_scale": 10,   # off per point of the capturing piece
    "capture_loss_scale": 1000,  # off per point of a recapture's net loss
}


def _points(game, piece):
    return game.capture_points.get(piece.type, 0)


def _centre_distance(board, square):
    row, col = board._name_to_coords(square)

    return max(abs(row - 6.5), abs(col - 6.5))


def _best_threat(game, piece):
    """Points of the best opponent piece `piece` attacks that is
    undefended or worth more than `piece`; 0 if none."""
    board = game.board
    mine = _points(game, piece)
    best = 0

    for square in attacked_squares(board, piece):
        other = board.piece_at(square)

        if (
            other is None or other.zombie or other.color == piece.color
            or other.type is PieceType.KING
        ):
            continue

        value = _points(game, other)

        if value <= best:
            continue

        defended = [
            p for p in attackers_of(board, square, other.color)
            if p is not other
        ]

        if not defended or value > mine:
            best = value

    return best


def move_features(game, move):
    """
    What the ordering needs to know about `move` (a dict of plain values),
    found with one make/undo. Separate from the weights, so the tuner can
    compute the features once and try many weightings.

    Within one search (game.feature_cache, made by SearchPlayer._prepare)
    the answer is remembered by position and move: iterative deepening
    meets the same positions at every depth, and quiet moves of the
    players transpose.
    """
    cache = getattr(game, "feature_cache", None)

    if cache is None:
        return _move_features(game, move)

    key = (
        game.board.hash, tuple(game.active_players),
        move.from_square, move.to_square, move.promotion,
    )
    found = cache.get(key)

    if found is None:
        found = cache[key] = _move_features(game, move)

    return found


def _move_features(game, move):
    board = game.board
    piece = move.piece
    mover = piece.color
    is_king = piece.type is PieceType.KING

    from_loss = 0 if is_king else exchange_loss(
        game, move.from_square, piece, mover
    )
    mobility_before = (
        len(attacked_squares(board, piece))
        if piece.type in MOBILITY_WEIGHT else 0
    )
    victim = move.captured_piece
    live_victim = victim is not None and not victim.zombie

    if live_victim and victim.type is PieceType.KING:
        return {"mate": True, "checked": 1}     # taking a king is a mate

    centre_gain = (
        _centre_distance(board, move.from_square)
        - _centre_distance(board, move.to_square)
    )

    game.make_move(move)

    try:
        opponents = [c for c in game.active_players if c != mover]
        checked = []

        for color in opponents:
            king = board.king_of(color)

            if king is not None and is_square_attacked(
                board, king.square, mover
            ):
                checked.append(color)

        mate = any(not has_legal_move(game, c) for c in checked)

        if mate:
            return {"mate": True, "checked": len(checked)}

        blunder = is_obvious_blunder(game, move)
        to_loss = 0 if is_king else exchange_loss(
            game, piece.square, piece, mover
        )
        mobility_after = (
            len(attacked_squares(board, piece))
            if piece.type in MOBILITY_WEIGHT else 0
        )
        threat = 0 if is_king else _best_threat(game, piece)
    finally:
        game.undo_move()

    return {
        "mate": False,
        "checked": len(checked),
        "blunder": blunder,
        "kind": piece.type,
        "piece_points": _points(game, piece),
        "gain": _points(game, victim) if live_victim else 0,
        "live_victim": live_victim,
        "dead_victim": victim is not None and not live_victim,
        "promotion": move.promotion is not None,
        "castle": move.is_castle,
        "from_loss": from_loss,
        "to_loss": to_loss,
        "threat": threat,
        "centre_gain": centre_gain,
        "mobility_gain": mobility_after - mobility_before,
    }


def combine(f, w=None):
    """The ordering score (higher = look at it earlier) from features."""
    w = w or DEFAULT_WEIGHTS
    t = w["tiers"]

    if f["mate"]:
        return MATE + 1000 * f["checked"]

    kind = f["kind"]
    small = w["centre"].get(kind, 0) * f["centre_gain"]
    small += w["mobility"].get(kind, 0) * f["mobility_gain"]

    if f["castle"]:
        small += w["castle"]
    elif kind is PieceType.KING:
        small -= w["king_move"]

    if f["live_victim"]:
        gain = f["gain"]

        if f["blunder"]:
            return t["blunder"] + 10 * gain

        score = (
            t["capture"] + w["capture_gain_scale"] * gain
            - f["piece_points"] * w["capture_piece_scale"]
        )

        if f["to_loss"] == 0:
            score += t["free_capture"]
        else:
            score -= w["capture_loss_scale"] * max(0, f["to_loss"] - gain)

        return score + small

    if f["blunder"] and not f["promotion"]:
        return t["blunder"] + small         # (a hung piece with a "check")

    if f["checked"]:
        # a check that hangs the piece it was made with comes after the
        # safe ones
        return (
            t["check"] + t["check_per_king"] * f["checked"] + small
            - w["capture_loss_scale"] * f["to_loss"]
        )

    if f["promotion"]:
        return t["promotion"] + small

    if f["threat"]:
        return t["attack"] + w["threat_scale"] * f["threat"] + small

    if f["from_loss"] > f["to_loss"]:
        return t["escape"] + w["escape_scale"] * (
            f["from_loss"] - f["to_loss"]
        ) + small

    if f["dead_victim"]:
        return t["dead_capture"] + small

    return t["develop"] + small


def score_move(game, move, weights=None):
    """The ordering score of `move` (higher = look at it earlier)."""
    return combine(move_features(game, move), weights)


def order_tiered(game, moves, weights=None):
    """Sort `moves` in place, best first (see the module docstring)."""
    moves.sort(key=lambda m: (m.from_square, m.to_square, str(m.promotion)))
    scores = {id(m): score_move(game, m, weights) for m in moves}
    moves.sort(key=lambda m: scores[id(m)], reverse=True)

    return scores


def order_captures_quick(game, captures, nets=None):
    """
    Sort `captures` in place, best first, without making any move: by what
    the capture wins, less the capturing piece when the square is defended
    (the classic most-valuable-victim, least-valuable-attacker order, with
    the recapture counted). Used for the quiescence search, which keeps
    only its first few captures (game.quick_q_order). With a dict `nets`,
    fills id(move) -> net gain (victim less attacker when defended).
    """
    captures.sort(key=lambda m: (m.from_square, m.to_square, str(m.promotion)))

    if len(captures) < 2 and nets is None:
        return {}

    board = game.board
    points = game.capture_points
    opponents = game.active_players
    scores = {}

    for move in captures:
        victim = move.captured_piece
        gain = points.get(victim.type, 0) if victim is not None else 0
        mover = move.piece
        cost = points.get(mover.type, 0)
        mover_color = mover.color
        defended = False

        for color in opponents:
            if color != mover_color and has_attacker(
                board, move.to_square, color
            ):
                defended = True
                break

        net = gain - (cost if defended else 0)

        if nets is not None:
            nets[id(move)] = net

        scores[id(move)] = net * 1000 + gain * 10 - cost

    captures.sort(key=lambda m: scores[id(m)], reverse=True)

    return scores


_SLIDER_DIRECTIONS = {
    PieceType.ROOK: ROOK_DIRECTIONS,
    PieceType.BISHOP: BISHOP_DIRECTIONS,
    PieceType.QUEEN: QUEEN_DIRECTIONS,
    PieceType.DENOTED_QUEEN: QUEEN_DIRECTIONS,
}


def _checks_from(board, move, kings):
    """Would the piece, standing on move.to_square, attack one of the
    kings (a list of (square, row, col))? The square it leaves counts as
    empty. Direct checks only: a discovered check is not found."""
    piece = move.piece
    kind = piece.type
    row, col = board._name_to_coords(move.to_square)

    if kind is PieceType.KNIGHT:
        return any((kr - row, kc - col) in _KNIGHT_SET for _, kr, kc in kings)

    if kind is PieceType.PAWN:
        return any(
            (kr - row, kc - col) in PAWN_CAPTURES[piece.color]
            for _, kr, kc in kings
        )

    directions = _SLIDER_DIRECTIONS.get(kind)

    if directions is None:
        return False

    occupants = board._occupants
    targets = {square for square, _, _ in kings}
    leaving = move.from_square

    for line in _lines(board, row, col, directions):
        for name in line:
            if name in targets:
                return True

            if name != leaving and occupants[name] is not None:
                break

    return False


_KNIGHT_SET = frozenset(KNIGHT_OFFSETS)


def order_cheap(game, moves):
    """
    Sort `moves` in place, best first, without making any move (the tiered
    order's make/undo per move is most of its cost). Rough but quick:
    captures by net trade, promotions, then quiet moves by whether the
    piece steps onto an attacked square, escapes an attacked one, or
    heads for the centre. Meant for the plies below the root; the root
    keeps the full tiered order.
    """
    moves.sort(key=lambda m: (m.from_square, m.to_square, str(m.promotion)))
    board = game.board
    points = game.capture_points
    opponents = game.active_players
    scores = {}
    danger = {}                     # (square, color) -> attacked by anybody else
    kings_of = {}                   # mover colour -> the other kings

    def kings_for(mover):
        found = kings_of.get(mover)

        if found is None:
            found = []

            for c in opponents:
                king = board.king_of(c) if c != mover else None

                if king is not None:
                    r, k = board._name_to_coords(king.square)
                    found.append((king.square, r, k))

            kings_of[mover] = found

        return found

    def attacked(square, color):
        key = (square, color)
        found = danger.get(key)

        if found is None:
            found = danger[key] = any(
                c != color and is_square_attacked(board, square, c)
                for c in opponents
            )

        return found

    for move in moves:
        piece = move.piece
        mover = piece.color
        cost = points.get(piece.type, 0)
        victim = move.captured_piece
        is_king = piece.type is PieceType.KING

        if victim is not None and not victim.zombie:
            gain = points.get(victim.type, 0)
            net = gain - (cost if not is_king and attacked(move.to_square, mover) else 0)
            score = 100000 + net * 1000 + gain * 10 - cost
        elif move.promotion is not None:
            score = 90000
        else:
            score = 0

            if not is_king and _checks_from(board, move, kings_for(mover)):
                # a check: before the quiet moves, after the captures; one
                # that hangs the piece comes after the safe ones
                score = 50000 - (
                    cost * 100 if attacked(move.to_square, mover) else 0
                )

            if not is_king and cost > 1:
                if attacked(move.to_square, mover):
                    score -= cost * 100

                if attacked(move.from_square, mover):
                    score += cost * 60

            score += 5 * (
                _centre_distance(board, move.from_square)
                - _centre_distance(board, move.to_square)
            )

            if move.is_castle:
                score += 20
            elif is_king:
                score -= 30

            if victim is not None:       # a dead piece taken: tiny bonus
                score += 5

        scores[id(move)] = score

    moves.sort(key=lambda m: scores[id(m)], reverse=True)

    return scores
