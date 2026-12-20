from foursight.move import Move
from foursight.pieces import Color
from foursight.pieces import PieceType

def try_add_move(board, piece, moves, square_name):
    """
    Attempts to add a move to 'moves'.

    Returns:
        True  -> movement may continue (used by sliders)
        False -> movement must stop (friendly or enemy piece)
    """

    if not board.is_playable_square(square_name):
        return False

    occupant = board.piece_at(square_name)

    if occupant is None:
        moves.append(
            Move(
                from_square=piece.square,
                to_square=square_name,
                piece=piece
            )
        )
        return True

    if occupant.color != piece.color:
        moves.append(
            Move(
                from_square=piece.square,
                to_square=square_name,
                piece=piece,
                captured_piece=occupant
            )
        )

    return False

# The board's shape never changes, so the playable squares along each ray
# and at each step offset are worked out once per square and kept.
_KNIGHT_OFFSETS = (
    (2, 1), (2, -1),
    (-2, 1), (-2, -1),
    (1, 2), (1, -2),
    (-1, 2), (-1, -2),
)
_RAYS = {}
_STEPS = {}


def _ray_squares(board, row, col, directions):
    """Per direction, in order, the playable squares from the nearest
    outwards up to the edge or a void square."""
    key = (row, col, id(directions))
    lines = _RAYS.get(key)

    if lines is None:
        lines = []

        for dr, dc in directions:
            line = []
            r, c = row + dr, col + dc

            while 0 <= r < board.SIZE and 0 <= c < board.SIZE:
                name = board._coords_to_name(r, c)

                if not board.is_playable_square(name):
                    break

                line.append(name)
                r += dr
                c += dc

            lines.append(tuple(line))

        lines = _RAYS[key] = tuple(lines)

    return lines


def _step_squares(board, row, col, offsets):
    """The playable squares one step away, in the order of `offsets`."""
    key = (row, col, id(offsets))
    squares = _STEPS.get(key)

    if squares is None:
        found = []

        for dr, dc in offsets:
            r, c = row + dr, col + dc

            if 0 <= r < board.SIZE and 0 <= c < board.SIZE:
                name = board._coords_to_name(r, c)

                if board.is_playable_square(name):
                    found.append(name)

        squares = _STEPS[key] = tuple(found)

    return squares


def _step_moves(board, piece, offsets):
    moves = []
    occupants = board._occupants
    origin = piece.square
    color = piece.color
    row, col = board._name_to_coords(origin)

    for square_name in _step_squares(board, row, col, offsets):
        occupant = occupants[square_name]

        if occupant is None:
            moves.append(Move(from_square=origin, to_square=square_name,
                              piece=piece))
        elif occupant.color != color:
            moves.append(Move(from_square=origin, to_square=square_name,
                              piece=piece, captured_piece=occupant))

    return moves


def generate_knight_moves(board, piece):
    return _step_moves(board, piece, _KNIGHT_OFFSETS)


def generate_ray_moves(board, piece, directions):
    moves = []
    occupants = board._occupants
    origin = piece.square
    color = piece.color
    row, col = board._name_to_coords(origin)

    for line in _ray_squares(board, row, col, directions):
        for square_name in line:
            occupant = occupants[square_name]

            if occupant is None:
                moves.append(Move(from_square=origin, to_square=square_name,
                                  piece=piece))
                continue

            if occupant.color != color:
                moves.append(Move(from_square=origin, to_square=square_name,
                                  piece=piece, captured_piece=occupant))

            break

    return moves


ROOK_DIRECTIONS = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
]


def generate_rook_moves(board, piece):
    return generate_ray_moves(board, piece, ROOK_DIRECTIONS)


BISHOP_DIRECTIONS = [
    (1,1),
    (1,-1),
    (-1,1),
    (-1,-1),
]

def generate_bishop_moves(board, piece):
    return generate_ray_moves(
        board,
        piece,
        BISHOP_DIRECTIONS
    )


QUEEN_DIRECTIONS = (
    ROOK_DIRECTIONS +
    BISHOP_DIRECTIONS
)


def generate_queen_moves(board, piece):
    return generate_ray_moves(
        board,
        piece,
        QUEEN_DIRECTIONS
    )

KING_DIRECTIONS = [
    (1, 0), (-1, 0),
    (0, 1), (0, -1),
    (1, 1), (1, -1),
    (-1, 1), (-1, -1),
]


def generate_king_moves(board, piece):
    return _step_moves(board, piece, KING_DIRECTIONS)

PAWN_FORWARD = {
    Color.RED:    (1, 0),
    Color.YELLOW: (-1, 0),
    Color.BLUE:   (0, 1),
    Color.GREEN:  (0, -1),
}
PAWN_CAPTURES = {
    Color.RED: [
        (1, -1),
        (1, 1),
    ],
    Color.YELLOW: [
        (-1, -1),
        (-1, 1),
    ],
    Color.BLUE: [
        (-1, 1),
        (1, 1),
    ],
    Color.GREEN: [
        (-1, -1),
        (1, -1),
    ],
}

def pawn_on_start_square(board, piece):
    row, col = board._name_to_coords(piece.square)

    match piece.color:
        case Color.RED:
            return row == 1      # rank 2
        case Color.YELLOW:
            return row == 12     # rank 13
        case Color.BLUE:
            return col == 1      # file b
        case Color.GREEN:
            return col == 12     # file m

    return False
def pawn_reaches_promotion(piece, row, col):
    match piece.color:
        case Color.RED:
            return row == 7
        case Color.YELLOW:
            return row == 6
        case Color.BLUE:
            return col == 7
        case Color.GREEN:
            return col == 6

    return False


def generate_pawn_moves(board, piece):
    moves = []

    row, col = board._name_to_coords(piece.square)

    # =========================================================
    # 1. FORWARD MOVE (single push + optional double push)
    # =========================================================

    dr, dc = PAWN_FORWARD[piece.color]

    new_row = row + dr
    new_col = col + dc

    forward_square = None

    if 0 <= new_row < board.SIZE and 0 <= new_col < board.SIZE:
        forward_square = board._coords_to_name(new_row, new_col)

        if board.is_playable_square(forward_square):

            if board.piece_at(forward_square) is None:

                # ----------------------------
                # Promotion check (forward)
                # ----------------------------
                if pawn_reaches_promotion(piece, new_row, new_col):
                    moves.append(
                        Move(
                            from_square=piece.square,
                            to_square=forward_square,
                            piece=piece,
                            promotion=PieceType.DENOTED_QUEEN,
                        )
                    )
                else:
                    moves.append(
                        Move(
                            from_square=piece.square,
                            to_square=forward_square,
                            piece=piece,
                        )
                    )

                # ----------------------------
                # DOUBLE PUSH
                # ----------------------------
                if pawn_on_start_square(board, piece):

                    double_row = row + 2 * dr
                    double_col = col + 2 * dc

                    if (
                        0 <= double_row < board.SIZE
                        and 0 <= double_col < board.SIZE
                    ):
                        double_square = board._coords_to_name(
                            double_row,
                            double_col
                        )

                        if board.is_playable_square(double_square):

                            if board.piece_at(double_square) is None:

                                moves.append(
                                    Move(
                                        from_square=piece.square,
                                        to_square=double_square,
                                        piece=piece,
                                    )
                                )

    # =========================================================
    # 2. DIAGONAL CAPTURES (+ promotion on capture)
    # =========================================================

    for dr, dc in PAWN_CAPTURES[piece.color]:

        new_row = row + dr
        new_col = col + dc

        if not (0 <= new_row < board.SIZE and 0 <= new_col < board.SIZE):
            continue

        square_name = board._coords_to_name(new_row, new_col)

        if not board.is_playable_square(square_name):
            continue

        occupant = board.piece_at(square_name)

        if occupant is None:
            # En passant: an opponent's pawn just double-stepped over
            # this square and has not been moved since.
            for owner, (passed, pawn_square) in board.ep_targets.items():
                if owner == piece.color or passed != square_name:
                    continue

                victim = board.piece_at(pawn_square)

                if (
                    victim is not None
                    and victim.type == PieceType.PAWN
                    and victim.color == owner
                    and not victim.zombie
                ):
                    moves.append(
                        Move(
                            from_square=piece.square,
                            to_square=square_name,
                            piece=piece,
                            captured_piece=victim,
                            is_en_passant=True,
                            # a Blue pawn's skipped squares include c8 (Red's
                            # promotion rank), so the capture can promote
                            promotion=(
                                PieceType.DENOTED_QUEEN
                                if pawn_reaches_promotion(
                                    piece, new_row, new_col)
                                else None
                            ),
                        )
                    )

        elif occupant.color != piece.color:

            if pawn_reaches_promotion(piece, new_row, new_col):
                moves.append(
                    Move(
                        from_square=piece.square,
                        to_square=square_name,
                        piece=piece,
                        captured_piece=occupant,
                        promotion=PieceType.DENOTED_QUEEN,
                    )
                )
            else:
                moves.append(
                    Move(
                        from_square=piece.square,
                        to_square=square_name,
                        piece=piece,
                        captured_piece=occupant,
                    )
                )

    return moves

def generate_moves(board, piece):
    """
    Returns all pseudo-legal moves for a piece.
    (King safety/checks are handled later.)
    """

    if piece.type == PieceType.PAWN:
        return generate_pawn_moves(board, piece)

    elif piece.type == PieceType.KNIGHT:
        return generate_knight_moves(board, piece)

    elif piece.type == PieceType.BISHOP:
        return generate_bishop_moves(board, piece)

    elif piece.type == PieceType.ROOK:
        return generate_rook_moves(board, piece)
    
    elif piece.type in (PieceType.QUEEN, PieceType.DENOTED_QUEEN,):
        return generate_queen_moves(board, piece)

    elif piece.type == PieceType.KING:
        return generate_king_moves(board, piece)

    return []