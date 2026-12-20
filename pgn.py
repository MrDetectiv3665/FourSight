"""
Game records in the notation of the pasted chess.com game.

    1. d2-d4 .. b7-d7 .. g13-g12 .. Nn5-l6
    2. ...

One line per round, one entry per player still in the game, in the order
Red, Blue, Yellow, Green. Entries:

    d2-d4        pawn move (no letter)       Nn5-l6   knight move
    Bf14xNc11    bishop takes a knight       j13xBi12 pawn takes a bishop
    d7-d8=D      promotion (a promoted queen is "Q" in later moves)
    Qd10-d14+    check (+), double check (++), triple check (+++)
    O-O / O-O-O  castling
    R            the player resigned   S   the player was stalemated
    T            the player ran out of time
    Qc5-c4+#     the move that checkmates ends in "#"; the mated player gets
                 no entry (the "+" marks only the other kings in check)
"""

from foursight.pieces import Color, PieceType

LETTER = {
    PieceType.PAWN: "",
    PieceType.KNIGHT: "N",
    PieceType.BISHOP: "B",
    PieceType.ROOK: "R",
    PieceType.QUEEN: "Q",
    PieceType.DENOTED_QUEEN: "Q",
    PieceType.KING: "K",
}

SEAT_ORDER = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)

TERMINATION = {
    "insufficient_material": "Insufficient material",
    "no_progress": "50-move rule",
    "repetition": "Repetition",
    "last_standing": "Last player standing",
    "claim_win": "Claimed win",
    "max_plies": "Move limit",
}


def _sign(x):
    return (x > 0) - (x < 0)


def castle_text(board, move):
    """O-O when the rook is 3 files/ranks from the king, else O-O-O."""
    if move.rook is not None:
        r0, c0 = board._name_to_coords(move.from_square)
        r1, c1 = board._name_to_coords(move.rook.square)

        return "O-O" if max(abs(r1 - r0), abs(c1 - c0)) <= 3 else "O-O-O"

    r0, c0 = board._name_to_coords(move.from_square)
    r1, c1 = board._name_to_coords(move.to_square)
    dr, dc = _sign(r1 - r0), _sign(c1 - c0)

    r, c, steps = r0 + dr, c0 + dc, 1

    while 0 <= r < board.SIZE and 0 <= c < board.SIZE:
        square = board._coords_to_name(r, c)
        piece = board.piece_at(square) if board.square_exists(square) else None

        if piece is not None and piece.type is PieceType.ROOK:
            return "O-O" if steps <= 3 else "O-O-O"

        r, c, steps = r + dr, c + dc, steps + 1

    return "O-O"


def move_text(board, move, victim):
    """Notation of `move`, to be built BEFORE the move is made."""
    if move.is_castle:
        return castle_text(board, move)

    letter = LETTER[move.piece.type]

    if move.is_en_passant:
        text = f"{letter}{move.from_square}x{move.to_square}"
    elif victim is not None:
        text = (
            f"{letter}{move.from_square}x"
            f"{LETTER[victim.type]}{move.to_square}"
        )
    else:
        text = f"{letter}{move.from_square}-{move.to_square}"

    if move.promotion is not None:
        text += "=D"

    return text


def time_control_text(time_control):
    """1|7 -> "1+7"; no increment -> minutes, or seconds under a minute."""
    base, inc = time_control.base, time_control.increment

    if inc:
        return f"{base / 60:g}+{inc:g}"

    return f"{base / 60:g}" if base >= 60 else f"{base:g}s"


def record_log(match):
    """
    match.notation in the chess.com form: a checkmate is a "#" on the mating
    move (one "+" less, that check being the mate) and the mated player's own
    slot is left out.
    """
    log = [list(entry) for entry in match.notation]
    out = []

    for index, (color, text) in enumerate(log):
        if not text.startswith("#"):
            continue

        credit = match.mate_info.get(color, (None, True))[0]
        target = None

        for back in range(index - 1, -1, -1):
            other = log[back]

            if other is None:            # an entry already written as a mate
                continue

            if other[0] is color or other[1] in ("R", "S", "T"):
                continue

            if credit is None or other[0] is credit:
                target = other
                break

        if target is not None:
            body = target[1]
            stripped = body.rstrip("T")
            tail = body[len(stripped):]

            target[1] = stripped + "#" + tail
            log[index] = None
        else:
            log[index][1] = text.lstrip("#") or "T"

    merged = []

    for entry in log:
        if entry is None:
            continue

        # A move followed at once by its player's resignation is one entry
        # in the record: "Kh1-i1R".
        if (entry[1] == "R" and merged and merged[-1][0] is entry[0]
                and merged[-1][1] not in ("R", "S")
                and not merged[-1][1].endswith("R")):
            merged[-1][1] += "R"
            continue

        merged.append(entry)

    return [tuple(entry) for entry in merged]


def movetext(log):
    """log: [(Color, text)] in play order -> numbered lines."""
    lines = []
    row = []
    number = 0
    last = -1

    for color, text in log:
        index = SEAT_ORDER.index(color)

        if index <= last and row:
            lines.append(f"{number}. " + " .. ".join(row))
            row = []

        if not row:
            number += 1

        row.append(text)
        last = index

    if row:
        lines.append(f"{number}. " + " .. ".join(row))

    return lines


def search_tags(search_log):
    """One tag per seat that reported its searches:
    [SearchBlue "26:d2 b0.74 u0.69 r21.3; 30:d0F ..."], i.e. ply:depth
    reached (F = the instant fallback ran), budget, seconds used, clock left."""
    rows = {}

    for ply, color, remaining, used, note in search_log or []:
        depth = note.get("depth")
        budget = note.get("budget")
        text = f"{ply}:d{'?' if depth is None else depth}"

        if note.get("fallback"):
            text += "F"

        if note.get("mate_search"):
            text += "M"

        if note.get("partial"):
            text += "p%d" % note["partial"][0]     # moves re-searched deeper

        if budget is not None:
            text += f" b{budget:.2f}"

        text += f" u{used:.2f}"

        if note.get("stop") == "P":
            # deepening stopped because the next depth was predicted to need
            # this many seconds in all (a cap on that guess is `rcap10`)
            text += f" P{note['predicted']:.0f}"
        elif note.get("stop") in ("S", "C", "T"):
            text += " " + note["stop"]

        if remaining is not None:
            text += f" r{remaining:.1f}"

        rows.setdefault(color, []).append(text)

    return [(f"Search{c.name.capitalize()}", "; ".join(v))
            for c, v in rows.items()]


def format_pgn(match, names=None, elos=None, time_control=None,
               game_id=None, search_log=None):
    """
    names: {Color: name}; elos: {Color: rating}; time_control: TimeControl.
    Site, date and current-move tags are left out.
    """
    names = names or {}
    elos = elos or {}
    result = match.result
    points = result.points if result else match.points

    head = []

    if game_id is not None:
        head.append(("GameNr", game_id))

    if time_control is not None:
        head.append(("TimeControl", time_control_text(time_control)))

    from foursight.version import describe

    head += [
        ("Build", describe()),
        ("Variant", "FFA"),
        ("RuleVariants", "DeadKingWalking PromoteTo=D"),
        ("StartFen4", "4PC"),
    ]

    for color in SEAT_ORDER:
        label = color.name.capitalize()
        head.append((label, names.get(color, label)))

        if color in elos:
            head.append((f"{label}Elo", elos[color]))

    head.append((
        "Result",
        " - ".join(
            f"{names.get(c, c.name.capitalize())}: {points[c]}"
            for c in SEAT_ORDER
        ),
    ))
    head.append((
        "Termination",
        TERMINATION.get(result.reason, result.reason) if result
        else "Unterminated",
    ))
    head += search_tags(search_log)

    lines = [f'[{key} "{value}"]' for key, value in head]
    lines.append("")
    lines += movetext(record_log(match))

    return "\n".join(lines) + "\n"
