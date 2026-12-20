import random

from foursight.pieces import Color, PieceType

# Fixed seed so hashes are reproducible.
random.seed(42)

# Piece-square keys
PIECE_KEYS = {}

# Side-to-move keys
TURN_KEYS = {}

# Board squares
FILES = "abcdefghijklmn"
RANKS = range(1, 15)

for color in Color:

    TURN_KEYS[color] = random.getrandbits(64)

    for piece_type in PieceType:

        for file in FILES:
            for rank in RANKS:

                square = f"{file}{rank}"

                PIECE_KEYS[
                    (
                        color,
                        piece_type,
                        square,
                    )
                ] = random.getrandbits(64)

# Extra keys appended AFTER the piece/turn keys so those keep the values
# they always had.
#
# CASTLE_KEYS: present while an UNMOVED king or rook stands on a square
# (the right to castle depends on it). EP_KEYS: present while the player
# `color` has a pawn that just double-stepped over `square` and can be
# captured en passant.
CASTLE_KEYS = {}
EP_KEYS = {}

for color in Color:
    for file in FILES:
        for rank in RANKS:
            square = f"{file}{rank}"
            CASTLE_KEYS[(color, square)] = random.getrandbits(64)
            EP_KEYS[(color, square)] = random.getrandbits(64)

_CASTLERS = (PieceType.KING, PieceType.ROOK)


def piece_hash(piece):
    """Hash contribution of one piece: where it is, plus the castling
    key while it is an unmoved king or rook."""

    h = PIECE_KEYS[(piece.color, piece.type, piece.square)]

    if piece.type in _CASTLERS and not piece.has_moved:
        h ^= CASTLE_KEYS[(piece.color, piece.square)]

    return h


def compute_hash(game):

    h = 0

    for piece in game.board._pieces.values():
        h ^= piece_hash(piece)

    for color, (passed_square, _pawn_square) in game.board.ep_targets.items():
        h ^= EP_KEYS[(color, passed_square)]

    h ^= TURN_KEYS[game.turn]

    return h


def xor_piece(hash_value, piece):

    return hash_value ^ piece_hash(piece)


def xor_castle_right(hash_value, piece):
    """Add/remove just the castling key of `piece` (used when has_moved
    is restored by an undo)."""

    if piece.type in _CASTLERS:
        return hash_value ^ CASTLE_KEYS[(piece.color, piece.square)]

    return hash_value


def xor_en_passant(hash_value, color, passed_square):

    return hash_value ^ EP_KEYS[(color, passed_square)]


def xor_turn(hash_value, color):

    return hash_value ^ TURN_KEYS[color]
