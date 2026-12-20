"""
Tests for the safety checks of the style bots: leaves_piece_hanging,
mated_in_one, is_defended and drop_unsafe.

Run from the project root:  python -m pytest tests/test_careful.py -v
"""

from foursight.blunders import is_unsafe, leaves_piece_hanging, mated_in_one
from foursight.pieces import Color, PieceType
from foursight.styles import drop_unsafe, is_defended
from tests.test_blunders import find
from tests.test_quiescence import game_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def judged(fn, game, a, b):
    game.prune_min_loss = 2
    move = find(game, a, b)
    game.make_move(move)

    try:
        return fn(game, move)
    finally:
        game.undo_move()


# A red knight on e4 is taken by the blue pawn on d5 (and nothing defends it).
EN_PRISE = [
    (R, P.KING, "g1"), (R, P.KNIGHT, "e4"), (R, P.PAWN, "h2"),
    (B, P.KING, "a8"), (B, P.PAWN, "d5"),
    (Y, P.KING, "j14"), (G, P.KING, "n10"),
]


def test_a_quiet_move_that_ignores_a_piece_en_prise_is_flagged():
    game = game_from(EN_PRISE)

    assert judged(leaves_piece_hanging, game, "h2", "h3")


def test_moving_the_piece_away_is_not_flagged():
    game = game_from(EN_PRISE)

    assert not judged(leaves_piece_hanging, game, "e4", "f6")


def test_capturing_the_attacker_is_not_flagged():
    game = game_from(EN_PRISE)

    assert not judged(leaves_piece_hanging, game, "e4", "f6")


def test_a_move_in_a_calm_position_is_not_flagged():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e4"), (R, P.PAWN, "h2"),
        (B, P.KING, "a8"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])

    assert not judged(leaves_piece_hanging, game, "h2", "h3")


# Blue's king on a8 is mated by Qf8 whatever blue does with the pawn.
MATE_THREAT = [
    (B, P.KING, "a8"), (R, P.ROOK, "h7"), (R, P.ROOK, "h9"),
    (R, P.QUEEN, "f4"), (R, P.KING, "e2"), (Y, P.KING, "j12"),
    (G, P.KING, "k6"), (B, P.PAWN, "d4"),
]


def test_mated_in_one_sees_a_reply_that_mates():
    game = game_from(MATE_THREAT)
    game.turn = B

    assert judged(mated_in_one, game, "d4", "e4")


def test_mated_in_one_is_false_when_the_king_has_room():
    game = game_from([
        (B, P.KING, "d8"), (R, P.ROOK, "h7"), (R, P.KING, "e2"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"), (B, P.PAWN, "d4"),
    ])
    game.turn = B

    assert not judged(mated_in_one, game, "d4", "e4")


def test_is_defended_counts_pieces_that_are_not_pawns():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e4"), (R, P.ROOK, "e1"),
        (B, P.KING, "a8"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])

    assert is_defended(game.board, "e4", R)       # the rook defends it


def test_a_knight_defended_by_a_rook_is_defended_but_a_loose_one_is_not():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e4"), (R, P.KNIGHT, "j9"),
        (R, P.ROOK, "e1"), (B, P.KING, "a8"), (Y, P.KING, "j14"),
        (G, P.KING, "n10"),
    ])

    assert is_defended(game.board, "e4", R)
    assert not is_defended(game.board, "j9", R)


def test_drop_unsafe_removes_the_flagged_best_moves_only():
    game = game_from(EN_PRISE)
    bad = find(game, "h2", "h3")
    good = find(game, "e4", "f6")

    kept = drop_unsafe(game, [(10.0, bad), (5.0, good)])

    assert [m for _, m in kept] == [good]


def test_drop_unsafe_keeps_everything_when_nothing_is_safe():
    game = game_from(EN_PRISE)
    bad = find(game, "h2", "h3")
    also_bad = find(game, "h2", "h4")

    scored = [(10.0, bad), (9.0, also_bad)]

    assert drop_unsafe(game, scored) == scored


def test_is_unsafe_is_a_union_of_the_checks():
    game = game_from(EN_PRISE)

    assert judged(is_unsafe, game, "h2", "h3")
    assert not judged(is_unsafe, game, "e4", "f6")


ARENA11_BLUE_MOVE_11 = """\
1. Nj1-k3 .. Na10-c11 .. Nj14-k12 .. m11-l11
2. Ne1-f3 .. Na5-c4 .. Nk12-j10 .. m4-k4
3. Rd1-e1 .. b8-d8 .. g13-g11+ .. k4-j4
4. d2-d3 .. Ba9-b8 .. Ne14-f12 .. m6-l6
5. e2-e4 .. Nc4-e5 .. Bf14-i11 .. m7-k7
6. Bf1-e2 .. b4-c4 .. k13-k11 .. m5-k5
7. d3xc4 .. Ra4xc4 .. d13-d11 .. m9-k9
8. Re1-d1 .. Rc4xe4 .. Nj10-i8 .. m8-l8
9. Be2-f1 .. d8-e8 .. i13-i12 .. Nn10-l9
10. Rd1-d5 .. b10-c10 .. j13-j12 .. Nl9-m11
11. Nf3xNe5
"""


def test_the_guard_flags_a_move_that_opens_a_discovered_check_on_its_own_king():
    # arena 11, move 11: Blue's Bb8xe5 left only Yellow's own knight (f12)
    # in front of Blue's king on the h14-a7 diagonal: Nf12-e10+ was a
    # discovered check that won a tempo and then much more. The rook
    # recapture Re4xe5 keeps the bishop where it is.
    from foursight.blunders import discovered_threats, is_unsafe
    from foursight.replay import replay
    from foursight.rules import generate_all_legal_moves

    game = replay(ARENA11_BLUE_MOVE_11).game
    blue = game.turn
    before = discovered_threats(game, blue)
    verdicts = {}

    for move in generate_all_legal_moves(game, blue):
        key = (move.from_square, move.to_square)

        if key in (("b8", "e5"), ("e4", "e5")):
            game.make_move(move)
            try:
                verdicts[key] = is_unsafe(game, move, before)
            finally:
                game.undo_move()

    assert verdicts[("b8", "e5")] is True
    assert verdicts[("e4", "e5")] is False


def test_new_only_ignores_a_piece_that_was_already_en_prise():
    """The search's filter blames a move only for what it newly exposes:
    the knight on e4 hangs before h2-h3 as well, so h3 is not the cause."""
    game = game_from(EN_PRISE)
    game.prune_min_loss = 2
    move = find(game, "h2", "h3")
    game.make_move(move)

    try:
        assert leaves_piece_hanging(game, move)
        assert not leaves_piece_hanging(game, move, new_only=True)
        assert game.board.piece_at("h3") is move.piece   # state restored
    finally:
        game.undo_move()


def test_new_only_still_flags_a_piece_the_move_newly_exposes():
    # the red rook on e5 shields the knight on e4 from the blue rook on e8
    game = game_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e5"), (R, P.KNIGHT, "e4"),
        (B, P.KING, "a8"), (B, P.ROOK, "e9"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    game.prune_min_loss = 2
    move = find(game, "e5", "f5")
    game.make_move(move)

    try:
        assert leaves_piece_hanging(game, move, new_only=True)
    finally:
        game.undo_move()
