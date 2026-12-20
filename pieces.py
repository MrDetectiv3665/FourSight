from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


class Color(Enum):
    RED = auto()
    BLUE = auto()
    YELLOW = auto()
    GREEN = auto()

    # Enum's own __hash__ is Python code and the search hashes these
    # constantly (dict keys); identity hashing is the same thing, faster.
    __hash__ = object.__hash__


class PieceType(Enum):
    PAWN = auto()
    KNIGHT = auto()
    BISHOP = auto()
    ROOK = auto()
    QUEEN = auto()
    KING = auto()

    # FFA-specific concept
    DENOTED_QUEEN = auto()

    __hash__ = object.__hash__


class PieceState(Enum):
    ACTIVE = auto()
    CAPTURED = auto()
    ELIMINATED = auto()


@dataclass
class Piece:
    id: str
    color: Color
    type: PieceType
    state: PieceState = PieceState.ACTIVE

    square: Optional[str] = None

    has_moved: bool = False
    promoted: bool = False
    zombie: bool = False

    def is_active(self):
        return self.state == PieceState.ACTIVE

    def capture(self):
        self.state = PieceState.CAPTURED
        self.square = None

    def eliminate(self):
        self.state = PieceState.ELIMINATED
        self.square = None

    def move_to(self, square: str):
        self.square = square
        self.has_moved = True

    def promote_to_denoted_queen(self):
        self.type = PieceType.DENOTED_QUEEN
        self.promoted = True

    def short_name(self):
        c = self.color.name[0]
        t = self.type.name[:2]
        return f"{c}-{t}{self.id}"
