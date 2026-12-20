"""Read a Tetrarch / chess.com FEN4 position into a foursight Match.

    match = match_from_fen4(text)

Used for the opening-book start positions (books/book-ffa20k.txt of
Tetrarch): positions only, 8 plies of random moves from some setup.

What is carried over: piece placement, the side to move, the live seats,
the points, the en passant squares. Castling rights are kept only where
they can be used in our rules: the king stands on its home square
(CASTLING table) and the rook on the matching corner. The other setups of
the book (Blue and Green king and queen swapped in "classic", and the
team-style rg/by/byg openings) therefore lose castling for the colours
whose king is not on our home square, which makes them marginally
quieter than on chess.com, not illegal. Pieces of eliminated seats
("dr.." prefixes) are not supported: the book has none. A promoted queen
cannot be told from a queen in FEN4 and is read as a plain queen.
"""

from foursight.castling import CASTLING
from foursight.game import Game
from foursight.match import Match, TURN_ORDER
from foursight.pieces import Color, Piece, PieceType
from foursight.zobrist import compute_hash

_SEATS = "RBYG"
_TYPES = {"P": PieceType.PAWN, "N": PieceType.KNIGHT, "B": PieceType.BISHOP,
          "R": PieceType.ROOK, "Q": PieceType.QUEEN, "K": PieceType.KING}


def _files(n):
    return "abcdefghijklmn"[n]


def _split_meta(text):
    text = "".join(text.split())
    cut = text.rfind("-")

    if cut < 0:
        raise ValueError("no '-' in FEN4")

    meta, board_text = text[:cut], text[cut + 1:]
    fields = meta.split("-")

    if len(fields) not in (6, 7):
        raise ValueError(f"FEN4 metadata has {len(fields)} fields")

    return fields, board_text


def _flags(raw):
    parts = raw.split(",")

    if len(parts) != 4 or any(p not in ("0", "1") for p in parts):
        raise ValueError(f"expected four 0/1 values, got {raw!r}")

    return [p == "1" for p in parts]


def _ep_entries(extra):
    """The four en passant entries ('' or 'f12:f11') of the extra block."""
    key = "'enPassant':("
    at = extra.find(key)

    if at < 0:
        return [""] * 4

    body = extra[at + len(key):]
    body = body[:body.index(")")]
    return [e.strip("'") for e in body.split(",")]


def match_from_fen4(text):
    fields, board_text = _split_meta(text)
    turn = TURN_ORDER[_SEATS.index(fields[0])]
    out = _flags(fields[1])
    ck, cq = _flags(fields[2]), _flags(fields[3])
    points = [int(p) for p in fields[4].split(",")]
    extra = fields[6] if len(fields) == 7 else ""

    game = Game()
    board = game.board
    board.clear()
    rows = board_text.split("/")

    if len(rows) != 14:
        raise ValueError(f"FEN4 board has {len(rows)} ranks")

    counts = {}

    for row_index, row in enumerate(rows):
        rank = 14 - row_index
        file = 0

        for seg in row.split(","):
            if seg[0].isdigit():
                file += int(seg)
                continue

            if seg[0] == "d":
                raise ValueError("dead pieces are not supported")

            if seg[0] in "xX":
                file += 1
                continue

            color = TURN_ORDER[_SEATS.index(seg[0].upper())]
            kind = _TYPES[seg[1]]
            square = f"{_files(file)}{rank}"
            n = counts[(color, kind)] = counts.get((color, kind), 0) + 1
            piece = Piece(id=f"{color.name[0]}-{seg[1]}{n}", color=color,
                          type=kind, square=square, has_moved=True)
            board.add_piece(piece)
            file += 1

    for i, color in enumerate(TURN_ORDER):
        king = board.king_of(color)

        if king is None:
            continue

        for side, (king_home, rook_home, _kt, _rt, _name) in enumerate(
                CASTLING[color]):
            right = (ck, cq)[side][i]
            rook = board.piece_at(rook_home)

            if (right and king.square == king_home and rook is not None
                    and rook.color is color and rook.type is PieceType.ROOK):
                king.has_moved = False
                rook.has_moved = False

    for i, entry in enumerate(_ep_entries(extra)):
        if entry:
            passed, pawn = entry.split(":")
            board.ep_targets[TURN_ORDER[i]] = (passed, pawn)

    game.turn = turn
    game.active_players = [c for i, c in enumerate(TURN_ORDER) if not out[i]]
    board.hash = compute_hash(game)
    match = Match(game=game)
    match.points = {c: points[i] for i, c in enumerate(TURN_ORDER)}
    return match


def book_positions(path):
    """[(setup name, FEN4 text)] of a Tetrarch book file."""
    found = []

    for line in open(path, encoding="utf-8"):
        line = line.strip()

        if line and not line.startswith("#"):
            name, _, fen = line.partition(" ")
            found.append((name, fen))

    return found
