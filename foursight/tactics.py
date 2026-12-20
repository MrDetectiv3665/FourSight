from dataclasses import dataclass, field

from foursight.attacks import attacked_squares
from foursight.pieces import PieceType


@dataclass
class PiecePressure:
    piece: object
    attackers: list = field(default_factory=list)
    defenders: list = field(default_factory=list)
    pressure: float = 0.0
    pinned: bool = False
    # Subsets of `defenders` / `attackers` that are themselves the
    # blocker in some pin. A pinned defender may be unable to recapture;
    # a pinned attacker may be unable to capture. Whether it really is
    # unable depends on the pin line, which is for a later step.
    pinned_defenders: list = field(default_factory=list)
    pinned_attackers: list = field(default_factory=list)


@dataclass
class Pin:
    attacker: object
    pinned_piece: object
    protected_piece: object
    absolute: bool
    severity: float
    pressure: PiecePressure | None = None
    target_is_original_queen: bool = False


ROOK_DIRECTIONS = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
]

BISHOP_DIRECTIONS = [
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
]

QUEEN_DIRECTIONS = ROOK_DIRECTIONS + BISHOP_DIRECTIONS


def get_slider_directions(piece):
    """Return the directions in which this piece can attack."""

    if piece.type == PieceType.ROOK:
        return ROOK_DIRECTIONS

    if piece.type == PieceType.BISHOP:
        return BISHOP_DIRECTIONS

    if piece.type in (
        PieceType.QUEEN,
        PieceType.DENOTED_QUEEN,
    ):
        return QUEEN_DIRECTIONS

    return []


def detect_piece_pressure(game):
    """
    Detects which pieces are under attack, and by whom.

    Returns one PiecePressure for every piece of an active player that
    is attacked by at least one piece of a different active player:

        attackers: pieces of other active players attacking the square
        defenders: pieces of the target's own color attacking the square
        pinned:    True if the piece is the blocker in any pin found by
                   detect_pins (absolute, original-queen or relative)
        pinned_defenders / pinned_attackers:
                   the members of `defenders` / `attackers` that are
                   themselves pinned
        pressure:  left at 0.0. No formula has been chosen yet.

    Notes:
        - Only direct attacks are counted. X-rays (a rook behind a
          rook, a queen behind a bishop) are not.
        - Pieces of players not in game.active_players neither attack
          nor defend, and are not reported as targets.
        - A king appears when it is attacked, i.e. when it is in check.
    """

    return _build_pressure(game, detect_pins(game))


def detect_pins_with_pressure(game):
    """
    Same pins as detect_pins(game), but each Pin.pressure is filled in
    with the PiecePressure of its pinned piece.

    The pinned piece is always attacked by the pinning slider, so its
    PiecePressure.attackers always contains pin.attacker. Pin.pressure
    is None only when the pinned piece belongs to a player who is not
    in game.active_players (such pieces are not pressure targets).

    Pins are detected once and shared with the pressure pass.
    """

    pins = detect_pins(game)

    by_id = {
        entry.piece.id: entry
        for entry in _build_pressure(game, pins)
    }

    for pin in pins:
        pin.pressure = by_id.get(pin.pinned_piece.id)

    return pins


def _build_pressure(game, pins):
    """Shared implementation: pressure entries given already-found pins."""

    board = game.board

    active_pieces = []

    for color in game.active_players:
        active_pieces.extend(board.pieces_of_color(color))

    # square name -> every active piece that attacks that square
    hitters_by_square = {}

    for piece in active_pieces:
        for square in attacked_squares(board, piece):
            hitters_by_square.setdefault(square, []).append(piece)

    pinned_ids = {pin.pinned_piece.id for pin in pins}

    results = []

    for target in active_pieces:

        hitters = hitters_by_square.get(target.square, [])

        attackers = [p for p in hitters if p.color != target.color]

        if not attackers:
            continue

        defenders = [p for p in hitters if p.color == target.color]

        results.append(
            PiecePressure(
                piece=target,
                attackers=attackers,
                defenders=defenders,
                pressure=0.0,
                pinned=target.id in pinned_ids,
                pinned_defenders=[
                    p for p in defenders if p.id in pinned_ids
                ],
                pinned_attackers=[
                    p for p in attackers if p.id in pinned_ids
                ],
            )
        )

    return results


def detect_pins(game):
    """
    Detects absolute, original-queen, and relative pins.

    A pin exists when:
        1. An enemy sliding piece attacks along a ray.
        2. Exactly one piece blocks that ray.
        3. The next piece on that ray belongs to the blocker.

    Returns:
        A list of Pin objects.
    """

    board = game.board
    pins = []

    # Get all active pieces belonging to active players.
    active_pieces = []

    for color in game.active_players:
        active_pieces.extend(board.pieces_of_color(color))

    for attacker in active_pieces:

        directions = get_slider_directions(attacker)

        if not directions:
            continue

        attacker_row, attacker_col = board._name_to_coords(
            attacker.square
        )

        for dr, dc in directions:

            row = attacker_row + dr
            col = attacker_col + dc

            first_piece = None

            while (
                0 <= row < board.SIZE
                and 0 <= col < board.SIZE
            ):

                square = board._coords_to_name(row, col)

                # A void square interrupts the ray.
                if not board.is_playable_square(square):
                    break

                occupant = board.piece_at(square)

                if occupant is not None:

                    if first_piece is None:

                        # The first piece must belong to an enemy.
                        if occupant.color == attacker.color:
                            break

                        # An attacked king is check, not a pin.
                        if occupant.type == PieceType.KING:
                            break

                        # A dead piece (eliminated player) never moves,
                        # so it cannot be pinned.
                        if occupant.zombie:
                            break

                        first_piece = occupant

                    else:

                        # The second piece must belong to the
                        # same player as the first piece.
                        if occupant.color == first_piece.color:

                            protected_piece = occupant

                            absolute = (
                                protected_piece.type == PieceType.KING
                            )

                            original_queen = (
                                protected_piece.type == PieceType.QUEEN
                                and not getattr(
                                    protected_piece,
                                    "promoted",
                                    False
                                )
                            )

                            # A king is an absolute pin.
                            # An original queen gets its own
                            # classification.
                            # Other non-pawn pieces are relative pins.
                            if (
                                absolute
                                or original_queen
                                or protected_piece.type != PieceType.PAWN
                            ):

                                pins.append(
                                    Pin(
                                        attacker=attacker,
                                        pinned_piece=first_piece,
                                        protected_piece=protected_piece,
                                        absolute=absolute,
                                        severity=0.0,
                                        pressure=None,
                                        target_is_original_queen=original_queen,
                                    )
                                )

                        # The ray is blocked after the second piece,
                        # regardless of whether a pin was found.
                        break

                row += dr
                col += dc

    return pins