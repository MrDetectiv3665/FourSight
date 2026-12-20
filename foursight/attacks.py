"""
Attack geometry for FourSight.

attacked_squares(board, piece) answers: "which squares does this piece
attack?" It differs from movegen.generate_moves in two ways that matter
for attacker/defender detection:

    1. A square occupied by a FRIENDLY piece is attacked (that piece is
       defended). generate_moves never lists those squares.
    2. A pawn attacks its two capture diagonals whether or not anything
       stands there, and never attacks its forward square.

Rays stop at void squares and at the first occupied square (that
occupied square is included, nothing behind it is).

Direction tables and pawn capture offsets are imported from movegen so
the two modules cannot drift apart. KNIGHT_OFFSETS is a copy, because
movegen defines it inline inside generate_knight_moves.
"""

from foursight.movegen import (
    BISHOP_DIRECTIONS,
    KING_DIRECTIONS,
    PAWN_CAPTURES,
    QUEEN_DIRECTIONS,
    ROOK_DIRECTIONS,
)
from foursight.pieces import PieceType

KNIGHT_OFFSETS = [
    (2, 1), (2, -1),
    (-2, 1), (-2, -1),
    (1, 2), (1, -2),
    (-1, 2), (-1, -2),
]


def _in_bounds(board, row, col):
    return 0 <= row < board.SIZE and 0 <= col < board.SIZE


_STEPS = {}


def _step_attacks(board, row, col, offsets):
    """Squares reached by single jumps/steps, skipping void squares (worked
    out once per square: the board's shape never changes)."""
    key = (row, col, id(offsets))
    squares = _STEPS.get(key)

    if squares is None:
        found = []

        for dr, dc in offsets:
            r, c = row + dr, col + dc

            if not _in_bounds(board, r, c):
                continue

            name = board._coords_to_name(r, c)

            if board.is_playable_square(name):
                found.append(name)

        squares = _STEPS[key] = tuple(found)

    return squares


_LINES = {}


def _lines(board, row, col, directions):
    """The squares along each ray from (row, col) up to a void square or
    the edge, worked out once (the board's shape never changes)."""
    key = (row, col, id(directions))
    lines = _LINES.get(key)

    if lines is None:
        lines = []

        for dr, dc in directions:
            line = []
            r, c = row + dr, col + dc

            while _in_bounds(board, r, c):
                name = board._coords_to_name(r, c)

                if not board.is_playable_square(name):
                    break

                line.append(name)
                r += dr
                c += dc

            lines.append(tuple(line))

        lines = _LINES[key] = tuple(lines)

    return lines


def _ray_attacks(board, row, col, directions):
    """Squares along rays, ending at (and including) the first piece."""
    squares = []
    occupants = board._occupants

    for line in _lines(board, row, col, directions):
        for name in line:
            squares.append(name)

            if occupants[name] is not None:
                break

    return squares


def attacked_squares(board, piece):
    """
    Returns the list of square names attacked by `piece`.

    Occupied squares (friendly or enemy) are included when the piece
    attacks them. Whether the occupant is an enemy to capture or a
    friend being defended is for the caller to decide.
    """
    row, col = board._name_to_coords(piece.square)

    if piece.type == PieceType.PAWN:
        return _step_attacks(board, row, col, PAWN_CAPTURES[piece.color])

    if piece.type == PieceType.KNIGHT:
        return _step_attacks(board, row, col, KNIGHT_OFFSETS)

    if piece.type == PieceType.KING:
        return _step_attacks(board, row, col, KING_DIRECTIONS)

    if piece.type == PieceType.ROOK:
        return _ray_attacks(board, row, col, ROOK_DIRECTIONS)

    if piece.type == PieceType.BISHOP:
        return _ray_attacks(board, row, col, BISHOP_DIRECTIONS)

    if piece.type in (PieceType.QUEEN, PieceType.DENOTED_QUEEN):
        return _ray_attacks(board, row, col, QUEEN_DIRECTIONS)

    return []


_SLIDER_DIRS = {
    PieceType.ROOK: ROOK_DIRECTIONS,
    PieceType.BISHOP: BISHOP_DIRECTIONS,
    PieceType.QUEEN: QUEEN_DIRECTIONS,
    PieceType.DENOTED_QUEEN: QUEEN_DIRECTIONS,
}


def enemy_targets(board, piece):
    """[(square, occupant)] for the squares a knight or slider `piece`
    attacks that hold a live piece of another color, in the order of
    attacked_squares. The same squares as filtering attacked_squares, without
    building the list of every attacked square first."""
    row, col = board._name_to_coords(piece.square)
    color = piece.color
    occupants = board._occupants
    found = []

    if piece.type is PieceType.KNIGHT:
        for name in _step_attacks(board, row, col, KNIGHT_OFFSETS):
            other = occupants[name]

            if (other is not None and other.color is not color
                    and not other.zombie):
                found.append((name, other))

        return found

    for line in _lines(board, row, col, _SLIDER_DIRS[piece.type]):
        for name in line:
            other = occupants[name]

            if other is None:
                continue

            if other.color is not color and not other.zombie:
                found.append((name, other))

            break

    return found
