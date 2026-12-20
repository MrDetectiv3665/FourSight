"""
Placement-based evaluation: what matters is the final place, which is
decided by total points relative to the other three players.

For every player we estimate a "strength" in points:

    strength = points scored so far
             + material_weight    x the player's pieces' material (P1 N3 B5 R5 Q9)
             + development_weight x knights/bishops that have left home
             - check_penalty      if the player is in check

A player who is out of the game has just the points already scored.

The strengths are turned into an EXPECTED PLACE with a pairwise logistic
model: the chance that j finishes ahead of i is

    P(j ahead of i) = 1 / (1 + exp(-(strength_j - strength_i) / temperature))

    expected place of i = 1 + sum over the other players of P(j ahead of i)

The utility each player maximizes in the max^n search is the NEGATIVE of
that expected place, so a bigger number is always better, and
leading by 5 or by 50 points is not the same thing, but neither is
worth as much as moving from 2nd to 1st.

The four expected places always add up to 10 (a property of the model,
tested). This is the "Bradley-Terry" pairwise form, not Plackett-Luce;
it is cheap, smooth and has one scale (temperature).

EVERY NUMBER BELOW IS A PLACEHOLDER to be calibrated with arena games
(tools/tune_placement.py). Nothing here was fitted to data.

What the search sees: only capture points (Game.points). Checkmate,
stalemate and multi-check points are not scored inside the tree, except
that a node where the player to move has no legal moves is scored as a
checkmate (20 to the player who moved last) or a stalemate (20 to the
player who cannot move), by evaluate_terminal.
"""

import math
from dataclasses import dataclass

from foursight.endgame import mating_bonus
from foursight.evaluation import HOME_SQUARES, PIECE_VALUES, PositionEvaluation
from foursight.pieces import Color, PieceType

_COLORS = tuple(Color)
from foursight.rules import (
    _attacked_by_any_other_color, attacked_by_any, is_in_check,
    is_square_attacked,
)


@dataclass(frozen=True)
class PlacementParams:
    # Points of difference that make a 73% favorite. Smaller = the
    # evaluation cares more about every point.
    temperature: float = 10.0

    # Points of strength per point of own material still on the board
    # (a pawn is 1, a queen 9, a promoted queen 9: it moves like one).
    material_weight: float = 0.25

    # Points of strength per knight/bishop off its home square.
    development_weight: float = 0.3

    # Points of strength lost while in check.
    check_penalty: float = 1.0

    # Points of strength for closing in on a lone king with a queen or
    # rook (foursight.endgame); 0 turns it off.
    mating_weight: float = 6.0

    # King safety, from where the pieces stand (cheap, no attack maps):
    # points of strength for each own piece within 2 squares of the king
    # (up to 5), and taken off for each enemy knight, bishop, rook or queen
    # within 3 squares (up to 4). 0 turns them off; they are untuned.
    king_cover_weight: float = 0.0
    king_pressure_weight: float = 0.0

    # Pieces left hanging (see _hanging): points of strength lost per point
    # of material that would be lost. 0 turns it off; untuned.
    hanging_weight: float = 0.0

    checkmate_points: int = 20
    stalemate_points: int = 20

    # A position in which one player is left standing is the end of the
    # game: the places are the final ranking by points, not a logistic guess
    # (a mate that ends the game while ahead is worth place 1.000, where the
    # guess says 1.1). Off by default until it has been through an A/B.
    exact_end: bool = False
    late_winner_only: bool = False

    # Spec `pawnadv`: points of strength for a pawn with a clear road to its
    # promotion square, steeply more the nearer it is (PAWN_ADVANCE), scaled
    # by how empty the board is (_endgame_factor): the search cannot see a
    # promotion six moves away, so without this a pawn is worth 1 until the
    # move it promotes. 0 turns it off.
    pawn_weight: float = 0.0


@dataclass
class PlacementAssessment:
    points: float
    strength: float
    expected_place: float

    def total(self):
        """Utility for the search: higher is better. Minus the expected
        place; a hair of the player's points breaks ties (between equal
        expected places a player prefers more points, as a real one
        does)."""
        return -self.expected_place + TIE_POINTS * self.points


TIE_POINTS = 1e-5


def _logistic(x):
    x = max(-60.0, min(60.0, x))

    return 1.0 / (1.0 + math.exp(-x))


def expected_places(strengths, temperature):
    """{color: expected place}, from {color: strength}."""
    exp = math.exp
    items = list(strengths.items())
    places = {}

    for i, s_i in items:
        terms = []

        for j, s_j in items:
            if j != i:
                x = (s_j - s_i) / temperature

                # (the same as _logistic, written out: the evaluation
                # calls this at every leaf)
                if x > 60.0:
                    x = 60.0
                elif x < -60.0:
                    x = -60.0

                terms.append(1.0 / (1.0 + exp(-x)))

        # sum() of a list of floats: the same rounding as before
        places[i] = 1.0 + sum(terms)

    return places


# hundredths of a point of strength by the number of steps left to the
# promotion square (index 0 and 6 = nothing); whole numbers so that the sum
# does not depend on the order the pawns are visited in (the native search
# adds them in board order)
PAWN_ADVANCE = (0, 800, 512, 288, 128, 32, 0)

# (forward row step, forward column step, row or column of the promotion
# square) per colour; the pawn's own row or column gives the steps left
_PAWN_ROAD = {
    Color.RED: (1, 0, 7), Color.BLUE: (0, 1, 7),
    Color.YELLOW: (-1, 0, 6), Color.GREEN: (0, -1, 6),
}


def _endgame_factor(heavy_total):
    """1 with four or fewer pieces besides kings and pawns on the board
    (of the players still in), none at ten or more."""
    return max(0.0, min(1.0, (10 - heavy_total) / 6.0))


def _pawn_advance(board, playing):
    """{color: hundredths of a point} over the pawns of `playing` that have a
    clear road to the promotion square."""
    occupied = {board._name_to_coords(p.square) for p in board._pieces.values()}
    out = dict.fromkeys(playing, 0)

    for piece in board._pieces.values():
        if (
            piece.type is not PieceType.PAWN or piece.zombie
            or piece.color not in out
        ):
            continue

        dr, dc, goal = _PAWN_ROAD[piece.color]
        r, c = board._name_to_coords(piece.square)
        steps = (goal - r) * dr if dr else (goal - c) * dc

        if not 1 <= steps <= 5:
            continue

        if any((r + dr * k, c + dc * k) in occupied
               for k in range(1, steps + 1)):
            continue

        out[piece.color] += PAWN_ADVANCE[steps]

    return out


_COVER_RANGE, _PRESSURE_RANGE = 2, 3
_COVER_CAP, _PRESSURE_CAP = 5, 4


def _king_safety(board, color, playing, params, spots=None):
    """
    Cover (own pieces near the king) minus pressure (enemy pieces near it).
    `spots` is [(color, type, row, col)] of the live pieces, when the
    caller has already worked it out for the whole board.
    """
    king = board.king_of(color)

    if king is None:
        return 0.0

    if spots is None:
        spots = [
            (p.color, p.type, *board._name_to_coords(p.square))
            for p in board._pieces.values() if not p.zombie
        ]

    kr, kc = board._name_to_coords(king.square)
    cover = pressure = 0

    for pcolor, ptype, r, c in spots:
        if ptype is PieceType.KING and pcolor is color:
            continue                        # (the king itself)

        d = max(abs(r - kr), abs(c - kc))

        if pcolor is color:
            if d <= _COVER_RANGE:
                cover += 1
        elif (
            d <= _PRESSURE_RANGE and pcolor in playing
            and ptype is not PieceType.PAWN and ptype is not PieceType.KING
        ):
            pressure += 1

    return (
        params.king_cover_weight * min(cover, _COVER_CAP)
        - params.king_pressure_weight * min(pressure, _PRESSURE_CAP)
    )


def _hanging(game, color, playing):
    """
    Points `color` stands to lose on pieces that an opponent can take for
    a profit (foursight.blunders.exchange_loss), NOT counting the single
    worst one: a player is assumed to save one piece when it is its turn
    to move, so one hanging piece costs nothing and a fork (two) costs the
    smaller.
    """
    from foursight.blunders import exchange_loss

    board = game.board
    losses = []
    all_four = len(playing) == 4        # then one ray walk covers everybody

    for piece in board.pieces_of_color(color):
        if (
            piece.zombie or piece.type is PieceType.KING
            or piece.type is PieceType.PAWN
        ):
            continue

        if all_four:
            if not _attacked_by_any_other_color(board, piece.square, color):
                continue
        elif not attacked_by_any(
            board, piece.square, [c for c in playing if c != color]
        ):
            continue

        loss = exchange_loss(game, piece.square, piece, color)

        if loss:
            losses.append(loss)

    return sum(losses) - max(losses) if len(losses) > 1 else 0


def strengths_of(game, params, extra_points=None, out=()):
    """{color: strength} for all four colors."""
    points = dict(game.points)

    for color, extra in (extra_points or {}).items():
        points[color] += extra

    board = game.board
    playing = [
        c for c in game.active_players if c not in out
    ]

    strengths = {c: float(points[c]) for c in _COLORS}

    developed = dict.fromkeys(_COLORS, 0)
    material = dict.fromkeys(_COLORS, 0)
    heavy = dict.fromkeys(_COLORS, 0)   # live pieces other than king, pawns

    want_spots = params.king_cover_weight or params.king_pressure_weight
    spots = [] if want_spots else None

    for piece in board._pieces.values():
        color = piece.color

        if piece.zombie:
            continue

        if want_spots:
            spots.append((color, piece.type,
                          *board._name_to_coords(piece.square)))

        if color not in playing:
            continue

        material[color] += PIECE_VALUES[piece.type]

        if piece.type not in (PieceType.KING, PieceType.PAWN):
            heavy[color] += 1

        if (
            piece.type in (PieceType.KNIGHT, PieceType.BISHOP)
            and piece.square not in HOME_SQUARES[color]
        ):
            developed[color] += 1

    # Only a player with nothing but king and pawns can be a mating target.
    bare = {c for c in playing if not heavy[c]}

    if params.pawn_weight:
        advance = _pawn_advance(board, playing)
        scale = params.pawn_weight * _endgame_factor(
            sum(heavy[c] for c in playing)) / 100.0
    else:
        advance = None

    for color in playing:
        strengths[color] += (
            params.material_weight * material[color] / 100.0
            + params.development_weight * developed[color]
        )

        if advance is not None:
            strengths[color] += scale * advance[color]

        if is_in_check(board, color):
            strengths[color] -= params.check_penalty

        if params.hanging_weight:
            strengths[color] -= params.hanging_weight * _hanging(
                game, color, playing
            )

        if params.king_cover_weight or params.king_pressure_weight:
            strengths[color] += _king_safety(
                board, color, playing, params, spots
            )

        if params.mating_weight and bare:
            targets = bare - {color}

            if targets:
                strengths[color] += mating_bonus(
                    game, color, params.mating_weight, targets
                )

    return strengths


def final_places(game, extra_points=None):
    """{color: place} when the game is over: the ranking by points, a tie
    sharing its places."""
    points = dict(game.points)

    for color, extra in (extra_points or {}).items():
        points[color] += extra

    places = {}

    for color in _COLORS:
        mine = points[color]
        above = sum(1 for c in _COLORS if points[c] > mine)
        level = sum(1 for c in _COLORS if c is not color and points[c] == mine)
        places[color] = 1.0 + above + level / 2

    return places


def late_adjust(places, late, winner_only=False):
    """Adds `late` (a small cost per ply since the root) to the places of the
    exactly scored end. Added to every seat it also makes a LOSER prefer to lose
    sooner (its place rises with every ply); with `winner_only` (spec token
    `lateok`) only the seat that is first gets it, so a faster win is still
    preferred and a loss is not hurried."""
    if not winner_only:
        return {c: p + late for c, p in places.items()}

    best = min(places.values())

    return {c: p + (late if p == best else 0.0) for c, p in places.items()}


def evaluate_placement(game, params=None, extra_points=None, out=()):
    """
    PositionEvaluation whose players[color].total() is minus the expected
    place of that color. `out` lists colors to treat as already out of
    the game (points only).
    """
    params = params or game.eval_params or PlacementParams()

    strengths = strengths_of(game, params, extra_points, out)

    if params.exact_end and sum(
            1 for c in game.active_players if c not in out) <= 1:
        places = final_places(game, extra_points)
        root = getattr(game, "root_ply", None)

        if root is not None:
            # a win that comes sooner is better: without this a mate in one
            # and a mate in two both score exactly place 1.000 and the
            # search picks between them at random
            late = 1e-3 * max(0, len(game.history) - root)
            places = late_adjust(places, late, params.late_winner_only)
    else:
        places = expected_places(strengths, params.temperature)

    return PositionEvaluation(
        {
            color: PlacementAssessment(
                points=game.points[color]
                + (extra_points or {}).get(color, 0),
                strength=strengths[color],
                expected_place=places[color],
            )
            for color in game.active_players
        }
    )


def evaluate_terminal(game, params=None):
    """
    The player to move has no legal move. Checkmate: the player who made
    the last move gets the checkmate points. Stalemate: the player who
    cannot move gets the stalemate points. Either way that player is out.
    """
    params = params or game.eval_params or PlacementParams()

    mover = game.turn
    extra = {}

    if is_in_check(game.board, mover):
        credit = game.history[-1].move.piece.color if game.history else None

        if (
            credit is not None
            and credit != mover
            and credit in game.active_players
        ):
            extra[credit] = params.checkmate_points
    else:
        extra[mover] = params.stalemate_points

    return evaluate_placement(game, params, extra_points=extra, out=(mover,))