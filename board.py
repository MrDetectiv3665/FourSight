from dataclasses import dataclass
from typing import Optional, Dict
from foursight.pieces import Piece, PieceType, Color
from foursight.setup import START_POSITION
from collections import Counter
from foursight.zobrist import xor_piece, xor_en_passant

# ----------------------------
# Square
# ----------------------------

@dataclass(frozen=True)
class Square:
    """
    Immutable identity of a board square.
    Only occupant changes (handled via Board, not Square mutation).
    """
    name: str
    row: int
    col: int
    playable: bool


# ----------------------------
# Board
# ----------------------------

# (row, col) <-> square name, worked out once (the search asks millions of times)
_NAMES = {(r, c): f"{chr(ord('a') + c)}{r + 1}"
          for r in range(14) for c in range(14)}
_COORDS = {name: rc for rc, name in _NAMES.items()}


class Board:
    """
    14x14 Modern FFA board.

    Owns:
    - Squares
    - Piece placement (later)
    """

    SIZE = 14
    def is_playable_square(self, square: str) -> bool:
        return self._squares[square].playable
    def square_exists(self, square: str) -> bool:
        return square in self._squares
    def __init__(self):
        self._squares: Dict[str, Square] = {}
        self._occupants: Dict[str, Optional[object]] = {}
        self._pieces = {}
        self._kings = {}            # color -> king: a cache, checked on use
        self.hash = 0
        # En passant rights: owner Color -> (square the pawn passed over,
        # square the pawn now stands on). Kept until the owner moves again.
        self.ep_targets = {}
        self._init_squares()
    def pieces(self):
        return self._pieces.values()
    def piece_at(self, square: str):
        return self._occupants[square]
    def pieces_of_color(self, color):
        # (a list, not a generator: callers may change the board while
        # they walk it, and this is the hottest call in the search)
        return [p for p in self._pieces.values() if p.color is color]
    def king_of(self, color):
        """
        Returns the active king of the given color,
        or None if no king exists.
        """
        king = self._kings.get(color)

        if king is not None and self._pieces.get(king.id) is king:
            return king

        for piece in self._pieces.values():
            if piece.color is color and piece.type is PieceType.KING:
                self._kings[color] = piece

                return piece

        return None
    def add_piece(self, piece):
        self._pieces[piece.id] = piece
        self.set_occupant(piece.square, piece)
        self.hash = xor_piece(
            self.hash,
            piece,
        )


    # ----------------------------
    # Initialization
    # ----------------------------

    def _init_squares(self):
        for r in range(self.SIZE):
            for c in range(self.SIZE):
                name = self._coords_to_name(r, c)

                playable = self._is_playable(r, c)

                sq = Square(
                    name=name,
                    row=r,
                    col=c,
                    playable=playable
                )

                self._squares[name] = sq
                self._occupants[name] = None

    # ----------------------------
    # Coordinate system
    # ----------------------------

    def _coords_to_name(self, row: int, col: int) -> str:
        try:
            return _NAMES[(row, col)]
        except KeyError:                    # off the board: same text as before
            return f"{chr(ord('a') + col)}{row + 1}"

    def _name_to_coords(self, name: str):
        try:
            return _COORDS[name]
        except KeyError:
            file = ord(name[0]) - ord('a')
            rank = int(name[1:]) - 1
            return rank, file

    # ----------------------------
    # Playable mask (corners)
    # ----------------------------

    def _is_playable(self, r: int, c: int) -> bool:
        """
        Removes the 4 corner 3x3 regions:
        a1-c3, a12-c14, l12-n14, l1-n3
        """
        in_top_left = (r <= 2 and c <= 2)
        in_bottom_left = (r >= 11 and c <= 2)
        in_top_right = (r <= 2 and c >= 11)
        in_bottom_right = (r >= 11 and c >= 11)

        return not (in_top_left or in_bottom_left or in_top_right or in_bottom_right)

    # ----------------------------
    # Public API
    # ----------------------------

    def square(self, name: str) -> Square:
        return self._squares[name]

    def get_square(self, name: str) -> Square:
        return self.square(name)

    def square_at(self, row: int, col: int) -> Square:
        return self._squares[self._coords_to_name(row, col)]

    def occupant(self, name: str):
        return self._occupants[name]

    def set_occupant(self, name: str, piece):
        self._occupants[name] = piece
    
    def remove_piece(self, square: str):
        piece = self.piece_at(square)

        if piece is None:
            return

        self.hash = xor_piece(
            self.hash,
            piece,
        )

        del self._pieces[piece.id]

        self.set_occupant(square, None)


    def move_piece(self, from_square: str, to_square: str):
        piece = self.piece_at(from_square)

        if piece is None:
            raise ValueError(f"No piece on {from_square}")

        # Remove piece from hash at old square
        self.hash = xor_piece(self.hash, piece)

        self.set_occupant(from_square, None)

        piece.move_to(to_square)

        self.set_occupant(to_square, piece)

        # Add piece back at new square
        self.hash = xor_piece(self.hash, piece)

    # ----------------------------
    # Debug helpers
    # ----------------------------

    def dump_playable_map(self):
        for r in range(self.SIZE):
            row = ""
            for c in range(self.SIZE):
                sq = self.square_at(r, c)
                row += "." if sq.playable else "X"
            print(row)

    def set_en_passant(self, color, target):
        """Set (target = (passed_square, pawn_square)) or clear (None)
        the en passant right of `color`'s pawn, keeping the hash in step."""
        old = self.ep_targets.get(color)

        if old is not None:
            self.hash = xor_en_passant(self.hash, color, old[0])
            del self.ep_targets[color]

        if target is not None:
            self.ep_targets[color] = target
            self.hash = xor_en_passant(self.hash, color, target[0])

    def clear(self):
        self._pieces.clear()
        self.ep_targets.clear()
        self.hash = 0

        for sq in self._occupants:
            self._occupants[sq] = None

    def load_starting_position(self):
        self.clear()

        for square, color, piece_type, pid in START_POSITION:
            piece = Piece(
                id=pid,
                color=color,
                type=piece_type,
                square=square,
            )

            self.set_occupant(square, piece)
            self._pieces[pid] = piece
            self.hash = xor_piece(self.hash, piece)