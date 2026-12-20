from foursight.move import Move
from foursight.attacks import KNIGHT_OFFSETS, attacked_squares, enemy_targets
from foursight.movegen import (
    BISHOP_DIRECTIONS,
    KING_DIRECTIONS,
    PAWN_CAPTURES,
    ROOK_DIRECTIONS,
    generate_moves,
)
from foursight.castling import castling_moves
from foursight.pieces import Color
from foursight.pieces import PieceType


def is_square_attacked_slow(board, square, attacker_color):
    """
    Original implementation: generate every attack of every piece of
    attacker_color and look for `square`.

    Kept unchanged as the reference that is_square_attacked is tested
    against (tests/test_rules_attacks.py). Not used by the engine.
    """

    for piece in board.pieces_of_color(attacker_color):

        if piece.zombie:
            continue

        for attacked_square in generate_attacks(board, piece):
            if attacked_square == square:
                return True

    return False


_ROOK_LIKE = (PieceType.ROOK, PieceType.QUEEN, PieceType.DENOTED_QUEEN)
_BISHOP_LIKE = (PieceType.BISHOP, PieceType.QUEEN, PieceType.DENOTED_QUEEN)


# ---------------------------------------------------------------
# Precomputed geometry for the reverse attack scan
# ---------------------------------------------------------------
#
# Which squares neighbor which squares never changes, so it is worked
# out once and looked up by square name. The scan then touches only
# the board's occupant dict: no coordinate arithmetic, no square-name
# building and no playability checks while searching.
#
# For every square name `sq`:
#   _PAWN_SOURCES[color][sq]  squares where a pawn of `color` would
#                             attack sq
#   _KNIGHT_SQUARES[sq]       knight-jump squares
#   _KING_SQUARES[sq]         adjacent squares
#   _ROOK_RAYS[sq]            four rays of square names, nearest first,
#   _BISHOP_RAYS[sq]          each ending before a void square or the
#                             board edge
#
# All boards share one geometry (14x14 with four void corners), so the
# tables are built from the first board that asks.

_COLORS = tuple(Color)
_OTHERS = {c: tuple(o for o in Color if o is not c) for c in Color}
_GEOMETRY_READY = False
_PAWN_SOURCES = {}
_KNIGHT_SQUARES = {}
_KING_SQUARES = {}
_ROOK_RAYS = {}
_BISHOP_RAYS = {}


def _build_geometry(board):
    global _GEOMETRY_READY

    size = board.SIZE

    def inside(r, c):
        return 0 <= r < size and 0 <= c < size

    def name(r, c):
        return board._coords_to_name(r, c)

    def ray(row, col, dr, dc):
        squares = []
        r, c = row + dr, col + dc

        while inside(r, c):
            n = name(r, c)

            if not board.is_playable_square(n):
                break

            squares.append(n)
            r += dr
            c += dc

        return tuple(squares)

    for color in Color:
        _PAWN_SOURCES[color] = {}

    for row in range(size):
        for col in range(size):
            sq = name(row, col)

            for color in Color:
                _PAWN_SOURCES[color][sq] = tuple(
                    name(row - dr, col - dc)
                    for dr, dc in PAWN_CAPTURES[color]
                    if inside(row - dr, col - dc)
                )

            _KNIGHT_SQUARES[sq] = tuple(
                name(row + dr, col + dc)
                for dr, dc in KNIGHT_OFFSETS
                if inside(row + dr, col + dc)
            )

            _KING_SQUARES[sq] = tuple(
                name(row + dr, col + dc)
                for dr, dc in KING_DIRECTIONS
                if inside(row + dr, col + dc)
            )

            _ROOK_RAYS[sq] = tuple(
                ray(row, col, dr, dc) for dr, dc in ROOK_DIRECTIONS
            )

            _BISHOP_RAYS[sq] = tuple(
                ray(row, col, dr, dc) for dr, dc in BISHOP_DIRECTIONS
            )

    _GEOMETRY_READY = True


def adjacent_squares(board, square):
    """The squares a king on `square` could step to (playable squares
    only, whatever is standing on them)."""

    if not _GEOMETRY_READY:
        _build_geometry(board)

    return _KING_SQUARES[square]


def is_square_attacked(board, square, attacker_color):
    """
    Returns True if any active piece of attacker_color attacks square.

    Looks outward from `square` for attackers instead of generating
    every move of every enemy piece. Same answers as
    is_square_attacked_slow, including one quirk: a non-pawn piece does
    not "attack" a square holding its own side's piece (it could not
    move there), while a pawn's diagonals always count.
    """

    if not _GEOMETRY_READY:
        _build_geometry(board)

    occupants = board._occupants

    # Pawns attack diagonals whether or not the square is occupied.
    for source in _PAWN_SOURCES[attacker_color][square]:
        piece = occupants[source]

        if (
            piece is not None
            and piece.color is attacker_color
            and piece.type is PieceType.PAWN
            and not piece.zombie
        ):
            return True

    # Everything else cannot attack a square occupied by its own side.
    occupant = occupants[square]

    if occupant is not None and occupant.color is attacker_color:
        return False

    for source in _KNIGHT_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None
            and piece.color is attacker_color
            and piece.type is PieceType.KNIGHT
            and not piece.zombie
        ):
            return True

    for source in _KING_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None
            and piece.color is attacker_color
            and piece.type is PieceType.KING
            and not piece.zombie
        ):
            return True

    for line in _ROOK_RAYS[square]:
        for source in line:
            piece = occupants[source]

            if piece is not None:
                if (
                    piece.color is attacker_color
                    and piece.type in _ROOK_LIKE
                    and not piece.zombie
                ):
                    return True
                break

    for line in _BISHOP_RAYS[square]:
        for source in line:
            piece = occupants[source]

            if piece is not None:
                if (
                    piece.color is attacker_color
                    and piece.type in _BISHOP_LIKE
                    and not piece.zombie
                ):
                    return True
                break

    return False


def attacked_by_any(board, square, colors):
    """is_square_attacked for any of `colors` (a loop, not a generator:
    this is asked for every piece of every position)."""
    for color in colors:
        if is_square_attacked(board, square, color):
            return True

    return False


def attackers_of(board, square, color):
    """
    The live pieces of `color` that attack `square`, in no particular
    order. Unlike is_square_attacked this also counts a piece that
    "attacks" a square occupied by its own side (it defends it), which is
    what an exchange on the square needs.
    """

    if not _GEOMETRY_READY:
        _build_geometry(board)

    occupants = board._occupants
    found = []

    for source in _PAWN_SOURCES[color][square]:
        piece = occupants[source]

        if (
            piece is not None and piece.color is color
            and piece.type is PieceType.PAWN and not piece.zombie
        ):
            found.append(piece)

    for source in _KNIGHT_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None and piece.color is color
            and piece.type is PieceType.KNIGHT and not piece.zombie
        ):
            found.append(piece)

    for source in _KING_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None and piece.color is color
            and piece.type is PieceType.KING and not piece.zombie
        ):
            found.append(piece)

    for rays, kinds in (
        (_ROOK_RAYS[square], _ROOK_LIKE), (_BISHOP_RAYS[square], _BISHOP_LIKE),
    ):
        for line in rays:
            for source in line:
                piece = occupants[source]

                if piece is not None:
                    if (
                        piece.color is color and piece.type in kinds
                        and not piece.zombie
                    ):
                        found.append(piece)

                    break

    return found


def has_attacker(board, square, color):
    """
    True if attackers_of(board, square, color) would not be empty (the same
    test, stopping at the first attacker).
    """

    if not _GEOMETRY_READY:
        _build_geometry(board)

    occupants = board._occupants

    for source in _PAWN_SOURCES[color][square]:
        piece = occupants[source]

        if (
            piece is not None and piece.color is color
            and piece.type is PieceType.PAWN and not piece.zombie
        ):
            return True

    for source in _KNIGHT_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None and piece.color is color
            and piece.type is PieceType.KNIGHT and not piece.zombie
        ):
            return True

    for source in _KING_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None and piece.color is color
            and piece.type is PieceType.KING and not piece.zombie
        ):
            return True

    for rays, kinds in (
        (_ROOK_RAYS[square], _ROOK_LIKE), (_BISHOP_RAYS[square], _BISHOP_LIKE),
    ):
        for line in rays:
            for source in line:
                piece = occupants[source]

                if piece is not None:
                    if (
                        piece.color is color and piece.type in kinds
                        and not piece.zombie
                    ):
                        return True

                    break

    return False


def _attacked_by_any_other_color(board, square, own_color):
    """
    True if a piece of ANY color other than own_color attacks `square`.

    Equivalent to calling is_square_attacked once per other color, but
    each ray is walked once instead of three times. `square` must hold
    a piece of own_color (a king, in practice), which is what makes
    the "cannot attack its own side's square" quirk irrelevant here.
    """

    if not _GEOMETRY_READY:
        _build_geometry(board)

    occupants = board._occupants

    for color in _OTHERS[own_color]:
        for source in _PAWN_SOURCES[color][square]:
            piece = occupants[source]

            if (
                piece is not None
                and piece.color is color
                and piece.type is PieceType.PAWN
                and not piece.zombie
            ):
                return True

    for source in _KNIGHT_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None
            and piece.color is not own_color
            and piece.type is PieceType.KNIGHT
            and not piece.zombie
        ):
            return True

    for source in _KING_SQUARES[square]:
        piece = occupants[source]

        if (
            piece is not None
            and piece.color is not own_color
            and piece.type is PieceType.KING
            and not piece.zombie
        ):
            return True

    for line in _ROOK_RAYS[square]:
        for source in line:
            piece = occupants[source]

            if piece is not None:
                if (
                    piece.color is not own_color
                    and piece.type in _ROOK_LIKE
                    and not piece.zombie
                ):
                    return True
                break

    for line in _BISHOP_RAYS[square]:
        for source in line:
            piece = occupants[source]

            if piece is not None:
                if (
                    piece.color is not own_color
                    and piece.type in _BISHOP_LIKE
                    and not piece.zombie
                ):
                    return True
                break

    return False


def pawn_attack_squares(board, pawn):
    """
    Returns the squares attacked by a pawn.

    These are NOT the same as legal pawn moves.
    """

    row, col = board._name_to_coords(pawn.square)

    attacks = []

    if pawn.color == Color.RED:
        directions = [(1, -1), (1, 1)]

    elif pawn.color == Color.YELLOW:
        directions = [(-1, -1), (-1, 1)]

    elif pawn.color == Color.BLUE:
        directions = [(-1, 1), (1, 1)]

    elif pawn.color == Color.GREEN:
        directions = [(-1, -1), (1, -1)]

    else:
        return attacks

    for dr, dc in directions:

        r = row + dr
        c = col + dc

        if not (0 <= r < board.SIZE and 0 <= c < board.SIZE):
            continue

        square = board.square_at(r, c)

        if square.playable:
            attacks.append(square.name)

    return attacks

def is_in_check(board, color):

    king = board.king_of(color)

    if king is None:
        return False

    return _attacked_by_any_other_color(board, king.square, color)

def generate_attacks(board, piece):

    if piece.type == PieceType.PAWN:
        return pawn_attack_squares(board, piece)

    return [move.to_square for move in generate_moves(board, piece)]

# ---------------------------------------------------------------
# Reference implementation (original behavior, deliberately slow)
# ---------------------------------------------------------------

def is_in_check_slow(board, color):
    """Original is_in_check, built on is_square_attacked_slow."""

    king = board.king_of(color)

    if king is None:
        return False

    for attacker in Color:

        if attacker == color:
            continue

        if is_square_attacked_slow(board, king.square, attacker):
            return True

    return False


def generate_legal_moves_slow(game, piece):
    """
    Original legal-move test: make every pseudo-legal move, see whether
    the mover's king is in check, undo. Kept as the reference that
    generate_legal_moves is tested against. Not used by the engine.
    """

    legal_moves = []

    for move in generate_moves(game.board, piece):

        game.make_move(move)

        if not is_in_check_slow(game.board, piece.color):
            legal_moves.append(move)

        game.undo_move()

    if piece.type is PieceType.KING and not is_in_check_slow(
        game.board, piece.color
    ):
        legal_moves.extend(
            castling_moves(
                game.board,
                piece,
                lambda square: any(
                    is_square_attacked_slow(game.board, square, other)
                    for other in Color
                    if other != piece.color
                ),
            )
        )

    return legal_moves


def generate_all_legal_moves_slow(game, color):
    """Original generate_all_legal_moves. Reference only."""

    legal_moves = []

    for piece in game.board.pieces_of_color(color):

        if not piece.is_active():
            continue

        legal_moves.extend(generate_legal_moves_slow(game, piece))

    return legal_moves


# ---------------------------------------------------------------
# Legal moves without make/undo for most moves
# ---------------------------------------------------------------
#
# A pseudo-legal move of a non-king piece can leave its own king in
# check only if the king was ALREADY in check, or the piece is pinned
# against its own king (moving it opens a line to an enemy slider).
# So per player the code works out once:
#
#   in_check   is the king attacked right now?
#   pins       {square of own piece: squares it may still move to}
#              for each own piece that is the only thing between the
#              king and an enemy slider. Allowed squares are the line
#              from the king out to and including that slider: moving
#              along it keeps the line blocked, and capturing the
#              slider removes it.
#
# Then:
#   king has no square on the board   every move is legal (as before)
#   mover is a king, or in check      make/undo each move (as before)
#   mover is pinned                   keep moves ending on allowed squares
#   anything else                     every move is legal
#
# "Enemy" matches is_in_check: any piece of a different color.

class _KingSafety:
    __slots__ = ("king", "in_check", "pins")

    def __init__(self, king, in_check, pins):
        self.king = king
        self.in_check = in_check
        self.pins = pins


def _find_pins(board, king, color):
    occupants = board._occupants
    pins = {}

    for lines, types in (
        (_ROOK_RAYS[king.square], _ROOK_LIKE),
        (_BISHOP_RAYS[king.square], _BISHOP_LIKE),
    ):
        for line in lines:
            blocker = None

            for index, square in enumerate(line):
                piece = occupants[square]

                if piece is None:
                    continue

                if blocker is None:
                    if piece.color is not color:
                        # Enemy piece first: nothing of ours is pinned
                        # on this line (and the king is not in check,
                        # or this would not be called).
                        break

                    blocker = square
                    continue

                if (
                    piece.color is not color
                    and piece.type in types
                    and not piece.zombie
                ):
                    pins[blocker] = frozenset(line[: index + 1])

                break

    return pins


def _king_safety(board, color):
    king = board.king_of(color)

    if king is None:
        return _KingSafety(None, False, {})

    if not _GEOMETRY_READY:
        _build_geometry(board)

    if _attacked_by_any_other_color(board, king.square, color):
        return _KingSafety(king, True, {})

    return _KingSafety(king, False, _find_pins(board, king, color))


def next_to_walking_king(game, square, color):
    """Is `square` next to the king of a walking player other than `color`?
    A live king may not step there (chess.com): if it were not mate, the
    walking king could take it, and a walking king can never score."""
    walking = game.walking

    if not walking:
        return False

    board = game.board
    row, col = board._name_to_coords(square)

    for other in walking:
        if other is color:
            continue

        king = board.king_of(other)

        if king is None:
            continue

        r, c = board._name_to_coords(king.square)

        if max(abs(r - row), abs(c - col)) == 1:
            return True

    return False


def _filter_by_make_undo(game, color, moves, first_only=False):
    """The legal ones of `moves` (a make/undo test of each); with
    first_only, just the first legal one, in a list (empty if none)."""
    legal_moves = []

    for move in moves:

        game.make_move(move)

        if not is_in_check(game.board, color) and not (
            move.piece.type is PieceType.KING
            and next_to_walking_king(game, move.to_square, color)
        ):
            legal_moves.append(move)

            if first_only:
                game.undo_move()
                break

        game.undo_move()

    return legal_moves


def _legal_moves_for_piece(game, piece, safety, pseudo_moves=None,
                           first_only=False):
    """... with first_only the list may stop at the first legal move found
    (it is only good for asking whether there is one)."""
    if pseudo_moves is None:
        pseudo_moves = generate_moves(game.board, piece)

    if safety.king is None or not pseudo_moves:
        return pseudo_moves

    if (
        safety.in_check
        or piece.type is PieceType.KING
        or any(m.is_castle or m.is_en_passant for m in pseudo_moves)
    ):
        legal = _filter_by_make_undo(game, piece.color, pseudo_moves,
                                     first_only)

        if first_only and legal:
            return legal

        if (
            piece.type is PieceType.KING
            and not safety.in_check
            and not piece.has_moved
        ):
            board = game.board
            color = piece.color

            legal.extend(
                castling_moves(
                    board,
                    piece,
                    lambda square: _attacked_by_any_other_color(
                        board, square, color
                    ),
                )
            )

        return legal

    allowed = safety.pins.get(piece.square)

    if allowed is None:
        return pseudo_moves

    return [m for m in pseudo_moves if m.to_square in allowed]


def generate_legal_moves(game, piece):
    """
    Returns every legal move for a piece.
    """

    return _legal_moves_for_piece(
        game,
        piece,
        _king_safety(game.board, piece.color),
    )


def generate_legal_and_pseudo_moves(game, color):
    """
    Returns (legal_moves, pseudo_moves) for one player from a single
    pass over their pieces.

        legal_moves   same as generate_all_legal_moves(game, color)
        pseudo_moves  generate_moves for every piece of that color on
                      the board, legal or not. (Inactive pieces count
                      here but not in legal_moves, matching what the
                      two separate functions always did.)

    The evaluator needs both. Asking for them together means each
    piece's moves are generated once.
    """

    safety = _king_safety(game.board, color)

    legal_moves = []
    pseudo_moves = []

    for piece in game.board.pieces_of_color(color):

        moves = generate_moves(game.board, piece)

        pseudo_moves.extend(moves)

        if not piece.is_active():
            continue

        legal_moves.extend(
            _legal_moves_for_piece(game, piece, safety, moves)
        )

    return legal_moves, pseudo_moves


def generate_all_legal_moves(game, color):
    """
    Returns every legal move for one player.
    """

    safety = _king_safety(game.board, color)

    legal_moves = []

    for piece in game.board.pieces_of_color(color):

        if not piece.is_active():
            continue

        legal_moves.extend(
            _legal_moves_for_piece(game, piece, safety)
        )

    return legal_moves
def is_checkmate(game, color):
    """
    Returns True if the player's king is in check
    and the player has no legal moves.
    """

    if not is_in_check(game.board, color):
        return False

    return len(generate_all_legal_moves(game, color)) == 0
def is_stalemate(game, color):
    """
    Returns True if the player is NOT in check
    but has no legal moves.
    """

    if is_in_check(game.board, color):
        return False

    return len(generate_all_legal_moves(game, color)) == 0


def has_legal_move(game, color):
    """True if `color` has at least one legal move (stops at the first)."""
    board = game.board
    safety = _king_safety(board, color)
    king = safety.king
    king_first = safety.in_check

    # In check the king is the likeliest to have a move. Otherwise the
    # other pieces are the cheap ones to ask (a pin test, no make/undo for
    # each move) and the king, which needs a make/undo per step, goes last.
    if (
        king_first and king is not None and king.is_active()
        and _legal_moves_for_piece(game, king, safety, first_only=True)
    ):
        return True

    # Pawns first when not in check: the cheapest moves to generate.
    pieces = list(board.pieces_of_color(color))

    if not king_first:
        pieces.sort(key=_NOT_A_PAWN)

    for piece in pieces:
        if piece is king and king_first:
            continue

        if piece.is_active() and _legal_moves_for_piece(
                game, piece, safety, first_only=True):
            return True

    return False


def _NOT_A_PAWN(piece):
    return piece.type is not PieceType.PAWN


def generate_legal_live_captures(game, color):
    """
    The legal moves of `color` that take a live piece: the same moves
    generate_all_legal_moves would give that capture one, found without
    generating the others (a piece that attacks nothing is skipped).
    """
    board = game.board
    safety = _king_safety(board, color)
    captures = []

    for piece in board.pieces_of_color(color):
        if not piece.is_active():
            continue

        # (A pawn may take en passant, onto an empty square: with such a
        # right on the board pawns are not skipped.)
        if piece.type is not PieceType.KING and not (
            piece.type is PieceType.PAWN and board.ep_targets
        ):
            occupants = board._occupants

            for square in attacked_squares(board, piece):
                other = occupants[square]

                if (
                    other is not None and other.color is not color
                    and not other.zombie
                ):
                    break
            else:
                continue

        pseudo = [
            m for m in generate_moves(board, piece)
            if m.captured_piece is not None and not m.captured_piece.zombie
        ]

        if not pseudo:
            continue

        captures.extend(
            m for m in _legal_moves_for_piece(game, piece, safety, pseudo)
            if m.captured_piece is not None and not m.captured_piece.zombie
        )

    return captures



_SLIDERS_AND_KNIGHTS = frozenset((
    PieceType.KNIGHT, PieceType.BISHOP, PieceType.ROOK, PieceType.QUEEN,
    PieceType.DENOTED_QUEEN,
))


def pseudo_live_captures(game, color):
    """
    Like generate_legal_live_captures, but without the legality test: the
    moves of `color` that take a live piece, only as far as the piece's
    own movement goes (it may leave the king in check). For a caller that
    orders them first and tests only the few it wants, with
    is_legal_capture.
    """
    board = game.board
    captures = []

    for piece in board.pieces_of_color(color):
        if not piece.is_active():
            continue

        if piece.type in _SLIDERS_AND_KNIGHTS:
            # Straight from the attack squares: the same captures, in the
            # same order, as filtering generate_moves (tested), without
            # generating the quiet moves.
            origin = piece.square

            for square, other in enemy_targets(board, piece):
                captures.append(Move(origin, square, piece,
                                     captured_piece=other))

            continue

        if piece.type is not PieceType.KING and not (
            piece.type is PieceType.PAWN and board.ep_targets
        ):
            occupants = board._occupants
            found = False

            for square in attacked_squares(board, piece):
                other = occupants[square]

                if (other is not None and other.color is not color
                        and not other.zombie):
                    found = True
                    break

            if not found:
                continue

        captures.extend(
            m for m in generate_moves(board, piece)
            if m.captured_piece is not None and not m.captured_piece.zombie
        )

    return captures


def is_legal_capture(game, move, safety):
    """Is `move` (from pseudo_live_captures) legal? `safety` is
    _king_safety(board, color) for the mover."""
    return bool(_legal_moves_for_piece(game, move.piece, safety, [move]))
