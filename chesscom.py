"""
Game records chess.com can open in its analysis board.

chess.com's own export (a game of Luxeix, 2026-12-12) looks like this:

    [Variant "Modern"]
    [FEN "XXX:8:2yRNBKQBNRXXX/XXXPPPPPPPPXXX/..."]
    ...
    1. h3 {[%clk 0:09:57.55] [%ts 2449]} 1. d4 {...} 1. g12 {...} 1. l8 {...}
    2. Qj4 ...

Every entry carries its round number, a line holds one round, the moves are
short (piece letter, `x` for a capture, the destination; a pawn capture
starts with the pawn's file: `kxl5`; a promoted queen is `D`), and a seat that
is out has no entry. Our own records (foursight.pgn) use the older
from-square-to-square form with " .. " between the entries; this module turns
a played Match, or one of those files, into the chess.com form.
"""

import re

from foursight import pgn as old
from foursight.match import Match
from foursight.pieces import Color, PieceType

# (the start position as chess.com writes it for its own games)
START_FEN = (
    "XXX:8:2yRNBKQBNRXXX/XXXPPPPPPPPXXX/XXX8XXX/:2:8bRP10:2:8gPR/NP10PN/"
    "BP10PB/QP10PK/KP10PQ/BP10PB/NP10PN/RP10PR/XXX8XXX/XXX:8:2rPPPPPPPPXXX/"
    "XXXRNBQKBNRXXX :r rKrQbKbQyKyQgKgQ - 0 1 - "
    "1d:v1*|s1*|v1s1*/5b prm/p8d mpt/20 slm/w zmb/~r"
)

LETTER = {
    PieceType.PAWN: "",
    PieceType.KNIGHT: "N",
    PieceType.BISHOP: "B",
    PieceType.ROOK: "R",
    PieceType.QUEEN: "Q",
    PieceType.DENOTED_QUEEN: "D",
    PieceType.KING: "K",
}

SEATS = old.SEAT_ORDER


def san(board, move, victim, legal):
    """The short notation of `move` (build it BEFORE the move is made).
    `legal` are the mover's legal moves, to tell two identical pieces apart."""
    if move.is_castle:
        return old.castle_text(board, move)

    piece = move.piece
    letter = LETTER[piece.type]
    capture = victim is not None or move.is_en_passant
    target = move.to_square

    if piece.type is PieceType.PAWN:
        origin = ""

        if capture:
            # the pawn's file; the whole square when another pawn of the
            # same file can take there too (side seats: m4xl5 and m6xl5)
            twin = any(m.piece.type is PieceType.PAWN and m is not move
                       and m.to_square == move.to_square
                       and m.piece.color is piece.color
                       and m.from_square[0] == move.from_square[0]
                       for m in legal)
            origin = (move.from_square if twin else move.from_square[0]) + "x"

        text = origin + target
    else:
        others = [m for m in legal
                  if m is not move and not m.is_castle
                  and m.piece.type is piece.type
                  and m.piece.color is piece.color
                  and m.to_square == move.to_square
                  and m.from_square != move.from_square]
        where = ""

        if others:
            file_, rank = move.from_square[0], move.from_square[1:]

            if all(m.from_square[0] != file_ for m in others):
                where = file_
            elif all(m.from_square[1:] != rank for m in others):
                where = rank
            else:
                where = move.from_square

        text = f"{letter}{where}{'x' if capture else ''}{target}"

    if move.promotion is not None:
        text += "=D"

    return text


def _record(text):
    """Replay `text` (one of our game files) keeping the short notation of
    every move, in play order. Returns (match, [(color, san)])."""
    cores = []
    original = Match._make

    def _make(self, move, mover, live=True):
        legal = list(self._legal) if getattr(self, "_legal", None) else []
        board = self.game.board
        victim = (None if move.is_en_passant or move.is_castle
                  else board.piece_at(move.to_square))
        cores.append(san(board, move, victim, legal))
        return original(self, move, mover, live=live)

    Match._make = _make

    try:
        from foursight.replay import replay
        match = Match(walking_king_random=False)

        try:
            replay(text, match)
        except Exception:
            pass                        # a truncated file: keep what played
    finally:
        Match._make = original

    return match, cores


def entries(match, cores):
    """[(round, color, text)] in the chess.com form."""
    log = old.record_log(match)
    out = []
    used = 0
    number = 0
    last = -1

    for color, text in log:
        index = SEATS.index(color)

        if index <= last:
            number += 1
        elif number == 0:
            number = 1

        last = index

        if text in ("R", "S", "T"):
            out.append((number, color, text))
            continue

        # a move entry: the short notation plus whatever follows the move in
        # our own record (+ checks, # mate, T/R flag or resignation)
        found = re.search(r"(\+*#?[TR]?)$", text)
        tail = found.group(1) if found else ""
        core = cores[used] if used < len(cores) else text[:len(text) - len(tail)]
        used += 1
        out.append((number, color, core + tail))

    return out


def format_chesscom(match, cores, names=None, time_control=None, date=None):
    """The record as chess.com writes it."""
    names = names or {}
    result = match.result
    points = result.points if result else match.points
    places = result.placements if result and result.placements else None
    rows = entries(match, cores)
    lines = []

    if date:
        lines.append(f'[Date "{date}"]')

    for color in sorted(SEATS, key=lambda c: c.name):
        lines.append(f'[{color.name.capitalize()} "'
                     f'{names.get(color, color.name.capitalize())}"]')

    lines.append(f'[FEN "{START_FEN}"]')
    lines.append('[GameOver "%d"]' % (1 if match.over else 0))
    lines.append('[RuleVariants "Anonymous"]')
    reason = result.reason if result else None

    if reason:
        lines.append('[Termination "%s"]' % old.TERMINATION.get(reason, reason))

    if time_control is not None:
        lines.append('[TimeControl "%d+%d"]' % (
            round(time_control.base), round(time_control.increment)))

    lines.append('[Variant "Modern"]')
    lines.append(f'[CurrentMove "{len(rows)}"]')
    lines.append("")

    current, row = None, []

    for number, _color, text in rows:
        if current is not None and number != current:
            lines.append(" ".join(row))
            row = []

        current = number
        row.append(f"{number}. {text}")

    if row:
        lines.append(" ".join(row))

    return "\n".join(lines) + "\n"


def convert_text(text, names=None, time_control=None, date=None):
    """One of our game files (the ' .. ' record) -> chess.com text."""
    match, cores = _record(text)
    return format_chesscom(match, cores, names=names,
                           time_control=time_control, date=date)
