"""
Castling for the four-player board.

Each color has a king on its home square and a rook in each corner of
its back row. Seen from the king, one rook is 3 squares away ("O-O") and
the other 4 squares away ("O-O-O"):

    Red     king h1    O-O: rook k1 -> i1, king -> j1
                       O-O-O: rook d1 -> g1, king -> f1
    Yellow  king g14   O-O: rook d14 -> f14, king -> e14
                       O-O-O: rook k14 -> h14, king -> i14
    Blue    king a7    O-O: rook a4 -> a6, king -> a5
                       O-O-O: rook a11 -> a8, king -> a9
    Green   king n8    O-O: rook n11 -> n9, king -> n10
                       O-O-O: rook n4 -> n7, king -> n6

The king moves two squares toward the rook and the rook lands on the
square the king crossed. As in ordinary chess: king and rook must not
have moved, every square between them must be empty, and the king may not
castle out of check, across a square an opponent attacks, or onto one.
Attacks by dead pieces (players who are out) do not count.
"""

from foursight.move import Move
from foursight.pieces import Color, PieceType

# color -> [(king_home, rook_home, king_to, rook_to, name)]
CASTLING = {
    Color.RED: [
        ("h1", "k1", "j1", "i1", "O-O"),
        ("h1", "d1", "f1", "g1", "O-O-O"),
    ],
    Color.YELLOW: [
        ("g14", "d14", "e14", "f14", "O-O"),
        ("g14", "k14", "i14", "h14", "O-O-O"),
    ],
    Color.BLUE: [
        ("a7", "a4", "a5", "a6", "O-O"),
        ("a7", "a11", "a9", "a8", "O-O-O"),
    ],
    Color.GREEN: [
        ("n8", "n11", "n10", "n9", "O-O"),
        ("n8", "n4", "n6", "n7", "O-O-O"),
    ],
}


def _between(board, a, b):
    """Squares strictly between two squares on the same rank or file."""
    r0, c0 = board._name_to_coords(a)
    r1, c1 = board._name_to_coords(b)
    dr = (r1 > r0) - (r1 < r0)
    dc = (c1 > c0) - (c1 < c0)

    squares = []
    r, c = r0 + dr, c0 + dc

    while (r, c) != (r1, c1):
        squares.append(board._coords_to_name(r, c))
        r, c = r + dr, c + dc

    return squares


def castling_moves(board, king, attacked):
    """
    Castling moves available to `king` (its color's king). `attacked`
    is attacked(square) -> True if an opponent attacks that square.
    The caller has already checked that the king is not in check.
    """

    if king.has_moved or king.zombie or king.type is not PieceType.KING:
        return []

    moves = []

    for king_home, rook_home, king_to, rook_to, _name in CASTLING[king.color]:

        if king.square != king_home:
            continue

        rook = board.piece_at(rook_home)

        if (
            rook is None
            or rook.type is not PieceType.ROOK
            or rook.color is not king.color
            or rook.has_moved
            or rook.zombie
        ):
            continue

        if any(board.piece_at(sq) is not None
               for sq in _between(board, king_home, rook_home)):
            continue

        crossed = _between(board, king_home, king_to)[0]

        if attacked(crossed) or attacked(king_to):
            continue

        moves.append(
            Move(
                from_square=king_home,
                to_square=king_to,
                piece=king,
                is_castle=True,
                rook=rook,
                rook_to=rook_to,
            )
        )

    return moves
