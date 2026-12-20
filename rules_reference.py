from foursight.movegen import generate_moves
from foursight.pieces import Color
from foursight.pieces import PieceType
def is_square_attacked(board, square, attacker_color):
    """
    Returns True if any active piece of attacker_color attacks square.
    """

    for piece in board.pieces_of_color(attacker_color):

        for attacked_square in generate_attacks(board, piece):
            if attacked_square == square:
                return True

    return False

def pawn_attack_squares(board, pawn):
    """
    Returns the squares attacked by a pawn.

    These are NOT the same as legal pawn moves.
    """

    row, col = board._name_to_coords(pawn.square)

    attacks = []

    if pawn.color == Color.RED:
        directions = [(1, -1), (1, 1)]

    elif pawn.color == Color.YELLOW:
        directions = [(-1, -1), (-1, 1)]

    elif pawn.color == Color.BLUE:
        directions = [(-1, 1), (1, 1)]

    elif pawn.color == Color.GREEN:
        directions = [(-1, -1), (1, -1)]

    else:
        return attacks

    for dr, dc in directions:

        r = row + dr
        c = col + dc

        if not (0 <= r < board.SIZE and 0 <= c < board.SIZE):
            continue

        square = board.square_at(r, c)

        if square.playable:
            attacks.append(square.name)

    return attacks

def is_in_check(board, color):

    king = board.king_of(color)

    if king is None:
        return False

    for attacker in Color:

        if attacker == color:
            continue

        if is_square_attacked(board, king.square, attacker):
            return True

    return False

def generate_attacks(board, piece):

    if piece.type == PieceType.PAWN:
        return pawn_attack_squares(board, piece)

    return [move.to_square for move in generate_moves(board, piece)]

def generate_legal_moves(game, piece):
    """
    Returns every legal move for a piece.
    """

    legal_moves = []

    pseudo_moves = generate_moves(game.board, piece)

    for move in pseudo_moves:

        game.make_move(move)

        if not is_in_check(game.board, piece.color):
            legal_moves.append(move)

        game.undo_move()

    return legal_moves
def generate_all_legal_moves(game, color):
    """
    Returns every legal move for one player.
    """

    legal_moves = []

    for piece in game.board.pieces_of_color(color):

        if not piece.is_active():
            continue

        legal_moves.extend(
            generate_legal_moves(game, piece)
        )

    return legal_moves
def is_checkmate(game, color):
    """
    Returns True if the player's king is in check
    and the player has no legal moves.
    """

    if not is_in_check(game.board, color):
        return False

    return len(generate_all_legal_moves(game, color)) == 0
def is_stalemate(game, color):
    """
    Returns True if the player is NOT in check
    but has no legal moves.
    """

    if is_in_check(game.board, color):
        return False

    return len(generate_all_legal_moves(game, color)) == 0
