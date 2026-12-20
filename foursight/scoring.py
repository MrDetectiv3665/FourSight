"""
Scoring and game-end rules for four-player free-for-all, as stated for
this project. Everything that is a number or a switch lives here so a
rule can be changed in one place.

Items marked ASSUMPTION were not specified (or were uncertain) and are
placeholders to confirm.
"""

from dataclasses import dataclass, field

from foursight.pieces import PieceType


def _capture_points():
    return {
        PieceType.PAWN: 1,
        PieceType.KNIGHT: 3,
        PieceType.BISHOP: 5,
        PieceType.ROOK: 5,
        PieceType.QUEEN: 9,
        # A promoted queen is worth 1 point to whoever captures it,
        # although it moves like a queen.
        PieceType.DENOTED_QUEEN: 1,
        PieceType.KING: 20,
    }


DEFAULT_CAPTURE_POINTS = _capture_points()


@dataclass
class ScoringRules:

    # Points for capturing a LIVE piece. Pieces of eliminated players
    # (dead pieces) are worth 0 and are handled in Match, not here.
    capture_points: dict = field(default_factory=_capture_points)

    # Awarded to the player whose move first made the position a
    # checkmate for the mated player (see Match._update_mate_states).
    checkmate_points: int = 20

    # An ACTIVE player who is stalemated on their own turn gets this
    # (the stalemated player, not the one who stalemated them) and is
    # eliminated.
    stalemate_points: int = 20

    # An INACTIVE player's king (it walked on after the owner resigned or
    # flagged) that gets stalemated: this pool is split between the
    # players still active. Each gets ceil(pool / players), which is how
    # 20 became 7 + 7 + 7 with three players left.
    walking_king_stalemate_pool: int = 20

    # Do inactive players' kings actually walk (random legal moves)? Turn
    # this off for analysis, where a king wandering off is a nuisance: the
    # king then stays where it is and its turns are simply skipped (it is
    # never mated or stalemated, so no points come from it either).
    walking_kings_move: bool = True

    # Checkmating an inactive player's walking king: 20 like any mate (the
    # server credited it, game 111919199 round 146; was assumed 0).
    walking_king_checkmate_points: int = 20

    # One move that leaves two / three opponents' kings in check.
    # (points if the mover is not a queen, points if it is a queen)
    # Nov 2026: the variants server showed +1 for a BISHOP fork of two kings
    # (arena.4 move 31; the help page says 5), so a double check is 1 and
    # a triple check 5 whatever the piece. Triple by a non-queen is inferred
    # (the queen values were confirmed: arena.4 move 98).
    double_check_points: tuple = (1, 1)
    triple_check_points: tuple = (5, 5)       # confirmed on the server: non-queen triple = 5

    # Last active player: this for each walking king still on the board
    # (owners who resigned or ran out of time and were not mated or
    # stalemated since). Claiming a win gives the survivor this once.
    live_king_points: int = 20

    # Each remaining active player when the game is drawn.
    draw_points: int = 10

    # A player may claim a win when exactly two players remain and they
    # lead every other player by at least this many points.
    claim_win_lead: int = 21

    # Draw conditions. Set a count to 0 / False to switch one off.
    repetition_draw: int = 3            # same position + same side to move

    # No capture and no pawn move for this many moves. A "move" is one
    # turn of the color that last captured or moved a pawn; the draw
    # comes when that color's turn would have come round this many times
    # (if that color is out, right after the color before it moves).
    no_progress_draw_moves: int = 50

    # Only kings left (any number of players); with exactly two players
    # left also a lone knight, two knights, or a lone bishop.
    insufficient_material_draw: bool = True

    # The draw above, while two or more players are still in. The server
    # stopped drawing these between 2026-11-08 (game 111892535, a lone
    # bishop) and 2026-11-23 (113236425 and 115398233: a king and a knight
    # against a king played on; 114497494: three bare kings played on).
    # The survivor-with-a-bare-king end after a flag or a mate (the
    # "insuff. material; Red +10, ..." games) is unaffected.
    insufficient_material_multi: bool = True