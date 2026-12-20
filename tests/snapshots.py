def board_snapshot(board):
    """
    Returns a deterministic snapshot of the current board state.

    Used to verify that:
        make_move()
        undo_move()

    restores the exact same position.
    """

    snapshot = []

    for piece in board.pieces():
        snapshot.append((
            piece.id,
            piece.square,
            piece.color,
            piece.type,
            piece.state,
            piece.has_moved,
            piece.promoted,
            piece.zombie,
        ))

    snapshot.sort(key=lambda p: p[0])

    return snapshot