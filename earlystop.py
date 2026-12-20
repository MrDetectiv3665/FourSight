"""
Ending an A/B game once the comparison is decided.

In tools/engine_ab.py two players use bot A and two use bot B, and the
score is the average place of each bot. When both players of one side are
certain to finish above both players of the other, the places are 1 and 2
against 3 and 4 whatever is played from then on, so playing on tells us
nothing. `side_decided` says when that is so.

What the losing side could still win (points never go down):
  * a player who is out of the game: nothing, except 20 for a walking
    king's mate (its king still walks);
  * a player still in: the live material of the others it could take, 20
    for each other player (a mate, a stalemate, or the walking kings of
    the last player standing) and `margin` for check points, which cannot
    be bounded tightly.
"""

from foursight.pieces import PieceType


def _reach(match, color, margin):
    points = match.points[color]
    active = match.game.active_players

    if color not in active:
        return points + (match.rules.live_king_points
                         if color in match.walking else 0)

    table = match.rules.capture_points
    material = sum(
        table.get(piece.type, 0)
        for piece in match.game.board._pieces.values()
        if piece.color != color and not piece.zombie
        and piece.type is not PieceType.KING
    )

    return (points + material
            + match.rules.live_king_points * (len(active) - 1) + margin)


def side_decided(match, winners, losers, margin=10):
    """True if every player in `winners` must finish above every player in
    `losers`, whatever is played from now on."""
    floor = min(match.points[c] for c in winners)
    ceiling = max(_reach(match, c, margin) for c in losers)

    return floor > ceiling


def comparison_decided(match, side_a, side_b, margin=10):
    """Which side is settled as first and second: 'a', 'b' or None."""
    if side_decided(match, side_a, side_b, margin):
        return "a"

    if side_decided(match, side_b, side_a, margin):
        return "b"

    return None
