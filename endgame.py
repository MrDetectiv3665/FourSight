"""
Finishing a won endgame: checkmate a player who has only a king (and a
couple of pawns) left, using a queen or a rook with the king's help.

The evaluation (not a scripted line) is told what progress looks like:

    area    how many squares the target king can still reach without
            stepping onto a square the attackers control. A rook "box"
            or a queen cutting off ranks and files shrinks it. Fewer is
            better.
    kings   how close our own king is to the target king. The last
            squares of a mate need the king's support (opposition, the
            queen a knight's move from the king).
    safe    (rooks only) the rook is at least 3 squares from the target
            king: out of its reach, so it need not move away every turn.

    bonus = mating_weight * (box * (1 + 2 * kings + 0.3 * safe)
                             + 0.4 * kings)                       (in points)

where box = (100 - area) / 100 and kings = (14 - distance) / 14.

The target is the opponent who is least able to stop us: the one with the
smallest area. A position where the target has no safe square and is not
in check is a stalemate (it would give THEM 20 points), so it earns
nothing; with the search seeing the stalemate a ply later, it is avoided.

Used by placement.strengths_of() when params.mating_weight > 0 and the
mating side has a queen or rook and the target only a king and at most
two pawns.
"""

from foursight.attacks import attacked_squares
from foursight.pieces import PieceType
from foursight.rules import is_square_attacked

ROOK_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
BISHOP_DIRECTIONS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
BOX_SIZE = 100.0
FAR = 14.0
MAX_TARGET_PAWNS = 2
KING_WEIGHT = 2.0         # bringing our king up matters more than tidying the box
ROOK_SAFE_WEIGHT = 0.3
KING_APPROACH = 0.4       # king-to-king closeness, even with no box yet


def _is_playable_square(row, col):
    """The board is 14x14 without the four 3x3 corners."""
    return (
        0 <= row < 14 and 0 <= col < 14
        and not ((row <= 2 or row >= 11) and (col <= 2 or col >= 11))
    )


# Square names and king neighbours by (row, col), built once: the area is
# measured thousands of times per search.
_NAME = {
    (r, c): chr(ord("a") + c) + str(r + 1)
    for r in range(14) for c in range(14) if _is_playable_square(r, c)
}
_NEIGHBOURS = {
    (r, c): [
        (r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
        if (dr or dc) and (r + dr, c + dc) in _NAME
    ]
    for (r, c) in _NAME
}


def _name(row, col):
    return chr(ord("a") + col) + str(row + 1)


def _playable(board, row, col):
    return (row, col) in _NAME


def attack_map(board, attackers, transparent):
    """
    Squares attacked by `attackers` (live pieces), as if the piece on
    `transparent` were not there, so a king stepping away from a line
    does not leave the squares behind it safe.
    """
    attacked = set()
    occupants = board._occupants

    for piece in attackers:
        kind = piece.type

        if kind in (PieceType.QUEEN, PieceType.DENOTED_QUEEN):
            directions = ROOK_DIRECTIONS + BISHOP_DIRECTIONS
        elif kind is PieceType.ROOK:
            directions = ROOK_DIRECTIONS
        elif kind is PieceType.BISHOP:
            directions = BISHOP_DIRECTIONS
        else:
            attacked.update(attacked_squares(board, piece))
            continue

        row0, col0 = board._name_to_coords(piece.square)

        for d_row, d_col in directions:
            row, col = row0 + d_row, col0 + d_col

            while (row, col) in _NAME:
                name = _NAME[(row, col)]
                attacked.add(name)

                if occupants[name] is not None and name != transparent:
                    break

                row, col = row + d_row, col + d_col

    return attacked


def king_area(board, king, attackers):
    """
    Number of squares (counting its own) the king can reach, moving one
    square at a time and never onto a square in `attackers`' control or
    one holding a live piece. Dead pieces can be walked over.
    """
    attacked = attack_map(board, attackers, king.square)
    occupants = board._occupants
    start = board._name_to_coords(king.square)
    seen = {start}
    frontier = [start]

    while frontier:
        square = frontier.pop()

        for nxt in _NEIGHBOURS[square]:
            if nxt in seen:
                continue

            name = _NAME[nxt]

            if name in attacked:
                continue

            occupant = occupants[name]

            if occupant is not None and not occupant.zombie:
                continue

            seen.add(nxt)
            frontier.append(nxt)

    return len(seen)


def _distance(board, a, b):
    row_a, col_a = board._name_to_coords(a)
    row_b, col_b = board._name_to_coords(b)

    return max(abs(row_a - row_b), abs(col_a - col_b))


def mating_bonus(game, color, weight, targets=None):
    """
    Points of strength for `color` for how close it is to mating a lone
    king (see the module docstring); 0 when there is nothing to mate or
    no queen or rook to do it with. `targets` limits which opponents are
    candidates (default: all of them).
    """
    board = game.board
    force = [
        p for p in board.pieces_of_color(color)
        if not p.zombie and p.type in (
            PieceType.QUEEN, PieceType.DENOTED_QUEEN, PieceType.ROOK
        )
    ]

    if not force:
        return 0.0

    best = None

    for target in game.active_players:
        if target == color or (targets is not None and target not in targets):
            continue

        live = [p for p in board.pieces_of_color(target) if not p.zombie]
        king = next((p for p in live if p.type is PieceType.KING), None)
        pawns = sum(1 for p in live if p.type is PieceType.PAWN)

        if king is None or len(live) - 1 - pawns > 0 or pawns > MAX_TARGET_PAWNS:
            continue

        attackers = [
            p for c in game.active_players if c != target
            for p in board.pieces_of_color(c) if not p.zombie
        ]
        area = king_area(board, king, attackers)
        in_check = is_square_attacked(board, king.square, color)

        if area <= 1 and not in_check:
            continue                    # stalemate: worth nothing to us

        if best is None or area < best[0]:
            best = (area, king, in_check)

    if best is None:
        return 0.0

    area, target_king, in_check = best
    box = max(0.0, (BOX_SIZE - area) / BOX_SIZE)
    own_king = board.king_of(color)
    near = 0.0

    if own_king is not None:
        near = max(0.0, (FAR - _distance(
            board, own_king.square, target_king.square
        )) / FAR)

    # A queen or rook kept out of the king's reach does not have to dodge
    # every move, which leaves moves free to bring our own king up.
    rooks = [p for p in force if p.type is PieceType.ROOK]
    safe = 0.0

    if rooks:
        safe = min(3, min(
            _distance(board, p.square, target_king.square) for p in rooks
        )) / 3.0

    # (bringing the king up counts even while the target still has the
    # whole board: the box is the first thing that is not there yet)
    return weight * (
        box * (1.0 + KING_WEIGHT * near + ROOK_SAFE_WEIGHT * safe)
        + KING_APPROACH * near
    )
