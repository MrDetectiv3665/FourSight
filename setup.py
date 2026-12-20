from foursight.pieces import Color, PieceType

# (square, color, piece type, id)

START_POSITION = [

    # RED
    ("d1", Color.RED, PieceType.ROOK,   "R-R1"),
    ("e1", Color.RED, PieceType.KNIGHT, "R-N1"),
    ("f1", Color.RED, PieceType.BISHOP, "R-B1"),
    ("g1", Color.RED, PieceType.QUEEN,  "R-Q"),
    ("h1", Color.RED, PieceType.KING,   "R-K"),
    ("i1", Color.RED, PieceType.BISHOP, "R-B2"),
    ("j1", Color.RED, PieceType.KNIGHT, "R-N2"),
    ("k1", Color.RED, PieceType.ROOK,   "R-R2"),

    ("d2", Color.RED, PieceType.PAWN, "R-P1"),
    ("e2", Color.RED, PieceType.PAWN, "R-P2"),
    ("f2", Color.RED, PieceType.PAWN, "R-P3"),
    ("g2", Color.RED, PieceType.PAWN, "R-P4"),
    ("h2", Color.RED, PieceType.PAWN, "R-P5"),
    ("i2", Color.RED, PieceType.PAWN, "R-P6"),
    ("j2", Color.RED, PieceType.PAWN, "R-P7"),
    ("k2", Color.RED, PieceType.PAWN, "R-P8"),

    # BLUE
    ("a4", Color.BLUE, PieceType.ROOK,   "B-R1"),
    ("a5", Color.BLUE, PieceType.KNIGHT, "B-N1"),
    ("a6", Color.BLUE, PieceType.BISHOP, "B-B1"),
    ("a7", Color.BLUE, PieceType.KING,   "B-K"),
    ("a8", Color.BLUE, PieceType.QUEEN,  "B-Q"),
    ("a9", Color.BLUE, PieceType.BISHOP, "B-B2"),
    ("a10", Color.BLUE, PieceType.KNIGHT, "B-N2"),
    ("a11", Color.BLUE, PieceType.ROOK,   "B-R2"),

    ("b4", Color.BLUE, PieceType.PAWN, "B-P1"),
    ("b5", Color.BLUE, PieceType.PAWN, "B-P2"),
    ("b6", Color.BLUE, PieceType.PAWN, "B-P3"),
    ("b7", Color.BLUE, PieceType.PAWN, "B-P4"),
    ("b8", Color.BLUE, PieceType.PAWN, "B-P5"),
    ("b9", Color.BLUE, PieceType.PAWN, "B-P6"),
    ("b10", Color.BLUE, PieceType.PAWN, "B-P7"),
    ("b11", Color.BLUE, PieceType.PAWN, "B-P8"),

    # YELLOW
    ("d14", Color.YELLOW, PieceType.ROOK,   "Y-R1"),
    ("e14", Color.YELLOW, PieceType.KNIGHT, "Y-N1"),
    ("f14", Color.YELLOW, PieceType.BISHOP, "Y-B1"),
    ("g14", Color.YELLOW, PieceType.KING,   "Y-K"),
    ("h14", Color.YELLOW, PieceType.QUEEN,  "Y-Q"),
    ("i14", Color.YELLOW, PieceType.BISHOP, "Y-B2"),
    ("j14", Color.YELLOW, PieceType.KNIGHT, "Y-N2"),
    ("k14", Color.YELLOW, PieceType.ROOK,   "Y-R2"),

    ("d13", Color.YELLOW, PieceType.PAWN, "Y-P1"),
    ("e13", Color.YELLOW, PieceType.PAWN, "Y-P2"),
    ("f13", Color.YELLOW, PieceType.PAWN, "Y-P3"),
    ("g13", Color.YELLOW, PieceType.PAWN, "Y-P4"),
    ("h13", Color.YELLOW, PieceType.PAWN, "Y-P5"),
    ("i13", Color.YELLOW, PieceType.PAWN, "Y-P6"),
    ("j13", Color.YELLOW, PieceType.PAWN, "Y-P7"),
    ("k13", Color.YELLOW, PieceType.PAWN, "Y-P8"),

    # GREEN
    ("n4", Color.GREEN, PieceType.ROOK,   "G-R1"),
    ("n5", Color.GREEN, PieceType.KNIGHT, "G-N1"),
    ("n6", Color.GREEN, PieceType.BISHOP, "G-B1"),
    ("n7", Color.GREEN, PieceType.QUEEN,  "G-Q"),
    ("n8", Color.GREEN, PieceType.KING,   "G-K"),
    ("n9", Color.GREEN, PieceType.BISHOP, "G-B2"),
    ("n10", Color.GREEN, PieceType.KNIGHT, "G-N2"),
    ("n11", Color.GREEN, PieceType.ROOK,   "G-R2"),

    ("m4", Color.GREEN, PieceType.PAWN, "G-P1"),
    ("m5", Color.GREEN, PieceType.PAWN, "G-P2"),
    ("m6", Color.GREEN, PieceType.PAWN, "G-P3"),
    ("m7", Color.GREEN, PieceType.PAWN, "G-P4"),
    ("m8", Color.GREEN, PieceType.PAWN, "G-P5"),
    ("m9", Color.GREEN, PieceType.PAWN, "G-P6"),
    ("m10", Color.GREEN, PieceType.PAWN, "G-P7"),
    ("m11", Color.GREEN, PieceType.PAWN, "G-P8"),
]
