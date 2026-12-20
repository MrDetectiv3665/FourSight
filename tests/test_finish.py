"""
Tests for foursight.finish: the style bots finish off a won ending.

Run from the project root:  python -m pytest tests/test_finish.py -v
"""

from foursight.botspecs import make_factory
from foursight.finish import finish_move
from foursight.pieces import Color, PieceType as P
from foursight.rules import generate_all_legal_moves, is_in_check
from tests.test_quiescence import match_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN

# Red queen and king against two lone kings; Qf8 mates the king on a8.
ENDING = [(R, P.KING, "g6"), (R, P.QUEEN, "f4"), (R, P.ROOK, "h9"), (R, P.ROOK, "h7"),
          (B, P.KING, "a8"), (Y, P.KING, "m10")]


class Holder:
    pass


def test_finish_move_mates_when_every_opponent_is_a_lone_king():
    match = match_from(ENDING, active=(R, B, Y))
    move = finish_move(Holder(), match)
    game = match.game

    assert move is not None
    game.make_move(move)

    assert is_in_check(game.board, B)
    assert not generate_all_legal_moves(game, B)


def test_finish_move_stays_out_when_an_opponent_has_a_piece():
    match = match_from(ENDING + [(Y, P.KNIGHT, "l10")], active=(R, B, Y))

    assert finish_move(Holder(), match) is None


def test_finish_move_stays_out_without_a_queen_or_rook():
    match = match_from(
        [(R, P.KING, "g6"), (R, P.BISHOP, "f4"), (B, P.KING, "a8")],
        active=(R, B),
    )

    assert finish_move(Holder(), match) is None


def test_the_style_bots_play_the_mate():
    for name in ("vulture", "minimax", "hunter", "snowball", "exec"):
        match = match_from(ENDING, active=(R, B, Y))
        decision = make_factory(name)(1).choose(match, None)
        game = match.game
        game.make_move(decision.action)

        assert is_in_check(game.board, B) or is_in_check(game.board, Y), name
        assert not generate_all_legal_moves(game, B) or \
            not generate_all_legal_moves(game, Y), name


# --- promoting the pawns first ---------------------------------------------

PAWN_ENDING = [(R, P.KING, "f6"), (R, P.PAWN, "g6"),
               (B, P.KING, "b11"), (Y, P.KING, "m11")]


def test_finish_move_works_towards_promotion_when_there_is_only_a_pawn():
    match = match_from(PAWN_ENDING, active=(R, B, Y))
    move = finish_move(Holder(), match)

    assert move is not None
    assert move.piece.type in (P.PAWN, P.KING)


def test_a_lone_pawn_gets_promoted_while_the_kings_wander():
    match = match_from(PAWN_ENDING, active=(R, B, Y))
    holder = Holder()

    for _ in range(12):
        if match.turn is R:
            move = finish_move(holder, match)
            assert move is not None
        else:
            move = match.legal_moves()[0]

        match.play(move)

        if any(p.type is P.DENOTED_QUEEN
               for p in match.game.board.pieces_of_color(R)):
            break
    else:
        raise AssertionError("the pawn was not promoted in time")


def test_the_pawn_is_not_pushed_into_the_enemy_king():
    # Blue's king stands on g8, in front of the pawn: the pawn must not be
    # given away by walking into it.
    match = match_from(
        [(R, P.KING, "f6"), (R, P.PAWN, "g7"),
         (B, P.KING, "h9"), (Y, P.KING, "m13")], active=(R, B, Y),
    )
    move = finish_move(Holder(), match)
    game = match.game
    game.make_move(move)
    pawn = next(p for p in game.board.pieces_of_color(R)
                if p.type in (P.PAWN, P.DENOTED_QUEEN))

    assert pawn.type is P.DENOTED_QUEEN or not any(
        m.to_square == pawn.square for m in generate_all_legal_moves(game, B)
    ) or any(
        m.to_square == pawn.square
        for m in generate_all_legal_moves(game, R)
        if m.piece is not pawn
    )
