"""
Draw conditions that can be read off a position alone, shared by the
game layer (match.py) and the search (search.py).
"""

from foursight.pieces import PieceType


def insufficient_material(game):
    """
    Only kings left, with any number of players. With exactly two
    players left also a lone knight, two knights, or a lone bishop (on
    the whole board, whoever owns them). Dead pieces do not count.
    """
    others = [
        piece.type
        for color in game.active_players
        for piece in game.board.pieces_of_color(color)
        if piece.type is not PieceType.KING and not piece.zombie
    ]

    if not others:
        return True

    if len(game.active_players) != 2:
        return False

    if len(others) == 1:
        return others[0] in (PieceType.KNIGHT, PieceType.BISHOP)

    return len(others) == 2 and all(
        t is PieceType.KNIGHT for t in others
    )