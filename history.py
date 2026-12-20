#history of the board

from dataclasses import dataclass

from foursight.move import Move
from foursight.pieces import Piece, PieceType


from foursight.pieces import Color

@dataclass
class MoveRecord:

    move: Move

    previous_turn: Color

    captured_piece: Piece | None

    previous_has_moved: bool

    previous_piece_type: PieceType

    previous_promoted: bool


    # The captured piece's own square (differs from move.to_square for
    # en passant).
    captured_square: str | None = None

    # The mover's en passant right before the move (restored on undo).
    previous_ep: tuple | None = None

    # Capture points this move scored (0 for a dead piece or no capture).
    points_gained: int = 0

    # Castling: where the rook came from and whether it had moved.
    rook_from: str | None = None
    rook_previous_has_moved: bool = False
