"""
Read moves written in the game-record notation (see foursight.pgn) and
play them on a Match.

    from foursight.replay import parse_move, replay

    move = parse_move(match, "Nj1-i3")     # a legal Move, or ValueError
    match = replay(text)                   # a whole pasted game

`text` is lines like  "1. h2-h3 .. b9-c9 .. e13-e12 .. m6-l6": one entry
per player still in the game, in turn order. An entry is a move, or R
(that player resigns), or a flag (T after the move). Check marks (+, ++, #) and the capture letter
(Bf14xNc11) are accepted but not needed; "d2d4" style input without the
dash is accepted too.
"""

import dataclasses
import re

from foursight.match import Match
from foursight.pieces import Color
from foursight.pgn import castle_text

# First game date on which the server is known to play on after the position
# the old rule drew (see scoring.insufficient_material_multi).
SERVER_NO_MULTI_DRAW = "20261123"

SEATS = {"r": Color.RED, "b": Color.BLUE, "y": Color.YELLOW, "g": Color.GREEN}

SQUARE = r"[a-n](?:1[0-4]|[1-9])"
MOVE = re.compile(
    rf"^(?P<piece>[NBRQK])?(?P<from>{SQUARE})[-x]?(?:[NBRQKP])?"
    rf"(?P<to>{SQUARE})(?P<promo>=[DQ])?[+#]*$"
)
ROUND = re.compile(r"^\s*\d+\.\s*")
# the 2026-12 record: algebraic moves with the usual disambiguation (Neg2,
# R1d3, dxc4, e8=D), no from-square and no " .. " between the colours
SAN = re.compile(
    rf"^(?P<piece>[NBRQKD])?(?P<ff>[a-n])?(?P<fr>1[0-4]|[1-9])?x?"
    rf"(?P<to>{SQUARE})(?:=(?P<promo>[DQNBR]))?[+#]*$"
)
RESULT = re.compile(r"^(?:[\d.]+-[\d.]+-[\d.]+-[\d.]+|\d/\d-\S+|\*)$")
NUMBER = re.compile(r"^\d+(?::\w+)?\.$")
TYPES = {"N": "KNIGHT", "B": "BISHOP", "R": "ROOK", "Q": "QUEEN", "K": "KING",
         "D": "DENOTED_QUEEN"}   # D: a pawn-promoted queen


def parse_move(match, text):
    """The legal move the notation `text` means, or ValueError."""
    token = text.strip()

    if token.endswith("#S"):             # mated, and stalemated when taken
        token = token[:-1]

    token = token.rstrip("+#")

    if not token:
        raise ValueError("empty move")

    legal = match.legal_moves()
    board = match.game.board

    if token.upper().replace("0", "O") in ("O-O", "O-O-O"):
        wanted = token.upper().replace("0", "O")
        found = [m for m in legal if m.is_castle
                 and castle_text(board, m) == wanted]

        if len(found) == 1:
            return found[0]

        raise ValueError(f"{wanted} is not possible now")

    parsed = MOVE.match(token)

    if parsed is None:
        return parse_san(legal, token, text)

    found = [
        m for m in legal
        if not m.is_castle
        and m.from_square == parsed["from"] and m.to_square == parsed["to"]
    ]

    if not found:
        # The king written as moving two squares (the Melee site's way of
        # writing a castle, `Kg14-e14`): the castle that ends there.
        found = [
            m for m in legal
            if m.is_castle
            and m.from_square == parsed["from"] and m.to_square == parsed["to"]
        ]

    if parsed["piece"]:
        letter = {"N": "KNIGHT", "B": "BISHOP", "R": "ROOK",
                  "Q": "QUEEN", "K": "KING"}[parsed["piece"]]
        found = [
            m for m in found
            if m.piece.type.name == letter
            or (letter == "QUEEN" and m.piece.type.name == "DENOTED_QUEEN")
        ]

    if not found:
        raise ValueError(f"{text.strip()} is not a legal move here")

    return found[0]


def _san_entries(line):
    """Entries of a line of the 2026-12 record: `1. Ni3 Nc9 Nf12 Nl9`, or
    `1. h4 {[%clk ..] [%ts ..]} 1. d7 {..}`. `T&Kd14` (flag, then the walking
    king's first step) is the old `Kd14T` and `R&Kh1` the old `Kh1R`."""
    line = re.sub(r"\{[^}]*\}|\([^)]*\)", " ", line)
    out = []
    seat = None

    for tok in line.split():
        if NUMBER.match(tok):
            # "30:b." names the colour the entry belongs to; it matters when
            # that colour is not the one the turn order expects (game
            # 114294384: Blue resigned in round 30 while Red's walking king
            # was due, and the record has no entry for it)
            seat = tok.split(":")[1].rstrip(".") if ":" in tok else None
            continue

        if RESULT.match(tok):
            continue

        if seat and tok in ("R", "T"):
            out.append(f"{tok}:{seat}")
            seat = None
            continue

        if tok.startswith("T&"):
            out.append(tok[2:] + "T")
        elif tok.startswith("R&"):
            out.append(tok[2:] + "R")
        else:
            out.append(tok)

    return out


def parse_san(legal, token, text):
    """The legal move written `Neg2`, `h4`, `dxc4`, `Bxi2`, `e13=D`."""
    san = SAN.match(token)

    if san is None:
        raise ValueError(f"cannot read move {text!r}")

    wanted = TYPES.get(san["piece"], "PAWN")
    found = []

    for m in legal:
        if m.is_castle or m.to_square != san["to"]:
            continue

        kind = m.piece.type.name

        if kind != wanted:
            continue

        if san["ff"] and m.from_square[0] != san["ff"]:
            continue

        if san["fr"] and m.from_square[1:] != san["fr"]:
            continue

        if san["promo"] and (m.promotion is None or m.promotion.name[0] != san["promo"]):
            continue

        found.append(m)

    if not found:
        raise ValueError(f"{text.strip()} is not a legal move here")

    if len(found) > 1:
        raise ValueError(f"{text.strip()} could be {len(found)} moves")

    return found[0]


def entries(text):
    """The move entries of a pasted game, in order."""
    out = []

    for line in text.strip().splitlines():
        if line.startswith("["):         # a tag line of a full record
            continue

        if " .. " not in line:
            out.extend(_san_entries(line))
            continue

        line = ROUND.sub("", line)
        # The server's analysis notes a better move in brackets after the
        # played one: "Qh7xd7+ ( .. Qh7-h4# )". It is not part of the game.
        line = re.sub(r"\([^)]*\)", "", line)

        if not line.strip():
            continue

        out.extend(part.strip() for part in line.split(" .. ") if part.strip())

    return out


def replay(text, match=None, on_entry=None, before_entry=None, entry_list=None):
    """
    Play a whole pasted game; returns the Match.

    A pasted game has the walking kings' moves in it, so they are played
    from the text (walking_king_random=False). An entry ending in T is a
    flag: the player runs out of time and the king's first walk follows in
    the same entry (it may be a castle, which the king could do before its
    pieces died). One ending in R is a move after which the player resigns. S (a stalemate) is not played: it is a consequence.
    on_entry(number, entry, match) is called after each entry, if given;
    before_entry(number, entry, match) just before a plain move is played (the
    position the mover saw). entry_list replaces the entries read from `text`
    (to feed a Match more entries as a game goes on).
    """
    match = match or Match(walking_king_random=False)
    date = re.search(r'\[(?:UTC)?Date "(\d{4})\.(\d\d)\.(\d\d)"', text)

    if date and "".join(date.groups()) >= SERVER_NO_MULTI_DRAW:
        match.rules = dataclasses.replace(
            match.rules, insufficient_material_multi=False)

    for number, entry in enumerate(entry_list if entry_list is not None else entries(text), 1):
        if match.over:
            if entry in ("S", "#"):      # the record's note of how it ended
                continue

            raise ValueError(f"game over before entry {number}: {entry}")

        who = match.turn
        match.last_mover = who
        match.movers = getattr(match, "movers", []) + [who]

        if entry == "R":
            match.resign(who)
            continue

        if entry[:2] in ("R:", "T:") and entry[2:] in SEATS:
            match.resign(SEATS[entry[2:]], "flag" if entry[0] == "T" else "resign")
            continue

        if entry in ("S", "#"):
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R") and len(entry) > 1
        entry = entry[:-1] if flagged or resigned else entry

        try:
            if flagged:
                match.flag(who)

            if not entry:                # a flag with no move: "T" alone
                continue

            before = match.points[who]

            if before_entry:
                before_entry(number, entry, match)

            match.play(parse_move(match, entry))

            if resigned and not match.over:
                # Game 107736375: Red's Kg1xNf1R scored nothing for the
                # knight; the resigning move is played but is worth no points.
                match.points[who] = before
                match.resign(who)

            if on_entry:
                on_entry(number, entry, match)
        except ValueError as error:
            raise ValueError(
                f"entry {number} ({who.name}): {entry}: {error}"
            ) from None

    return match