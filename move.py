from dataclasses import dataclass
from typing import Optional

from foursight.pieces import Piece, PieceType

@dataclass
class Move:
    from_square: str
    to_square: str

    piece: Piece
    captured_piece: Optional[Piece] = None

    promotion: Optional[PieceType] = None

    is_castle: bool = False
    is_en_passant: bool = False

    # Castling: the rook that goes with the king and where it lands.
    rook: Optional[Piece] = None
    rook_to: Optional[str] = None
