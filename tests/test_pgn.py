"""Tests for foursight.pgn. Run: python -m pytest tests/test_pgn.py -v"""

from foursight.arena import RandomPlayer, play_game
from foursight.clock import TimeControl
from foursight.game import Game
from foursight.match import Match
from foursight.move import Move
from foursight.pgn import (
    castle_text, format_pgn, move_text, movetext, time_control_text,
)
from foursight.pieces import Color, Piece, PieceType
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def board_with(*specs):
    game = Game()
    for i, (color, ptype, square) in enumerate(specs):
        game.board.add_piece(Piece(id=f"p{i}", color=color, type=ptype,
                                   square=square))
    return game.board


def test_plain_pawn_and_piece_moves():
    board = board_with((R, P.PAWN, "d2"), (R, P.KNIGHT, "e1"))

    pawn = board.piece_at("d2")
    knight = board.piece_at("e1")

    assert move_text(board, Move("d2", "d4", pawn), None) == "d2-d4"
    assert move_text(board, Move("e1", "d3", knight), None) == "Ne1-d3"


def test_capture_names_the_captured_piece_after_the_x():
    board = board_with((R, P.BISHOP, "f14"), (G, P.KNIGHT, "c11"),
                       (B, P.PAWN, "i12"), (R, P.PAWN, "j13"))
    bishop = board.piece_at("f14")

    assert move_text(board, Move("f14", "c11", bishop), board.piece_at("c11")) \
        == "Bf14xNc11"

    pawn = board.piece_at("j13")
    assert move_text(board, Move("j13", "i12", pawn), board.piece_at("i12")) \
        == "j13xi12"                     # captured pawn has no letter


def test_promotion_is_marked_D_and_the_piece_is_a_Q_afterwards():
    board = board_with((R, P.PAWN, "d7"))
    pawn = board.piece_at("d7")

    assert move_text(
        board, Move("d7", "d8", pawn, promotion=P.DENOTED_QUEEN), None
    ) == "d7-d8=D"

    pawn.type = P.DENOTED_QUEEN
    assert move_text(board, Move("d8", "e8", pawn), None) == "Qd8-e8"


def test_castling_side_from_rook_distance():
    board = board_with((R, P.KING, "h1"), (R, P.ROOK, "k1"),
                       (R, P.ROOK, "d1"))
    king = board.piece_at("h1")

    assert castle_text(board, Move("h1", "j1", king, is_castle=True)) == "O-O"
    assert castle_text(board, Move("h1", "f1", king, is_castle=True)) \
        == "O-O-O"


def test_rounds_group_by_turn_order_and_skip_missing_players():
    log = [(R, "a"), (B, "b"), (Y, "c"), (G, "d"),
           (R, "e"), (Y, "f"), (G, "g"), (R, "h"), (Y, "S")]

    assert movetext(log) == [
        "1. a .. b .. c .. d",
        "2. e .. f .. g",
        "3. h .. S",
    ]


def test_time_control_text():
    assert time_control_text(TimeControl.parse("1|7")) == "1+7"
    assert time_control_text(TimeControl.parse("10 min")) == "10"
    assert time_control_text(TimeControl.parse("30 sec")) == "30s"


def fake_clock():
    return 0.0


def test_full_game_record_has_headers_result_and_numbered_rounds():
    players = {c: RandomPlayer(i) for i, c in enumerate((R, B, Y, G))}
    outcome = play_game(players, TimeControl.parse("1|7"), max_plies=24,
                        clock=fake_clock)
    text = outcome.pgn(names={R: "Ann", B: "Bo", Y: "Cy", G: "Di"},
                       elos={R: 1500})

    lines = text.splitlines()

    assert '[TimeControl "1+7"]' in lines
    assert '[Variant "FFA"]' in lines
    assert '[Red "Ann"]' in lines and '[RedElo "1500"]' in lines
    assert not any(l.startswith(("[Site", "[Date", "[CurrentMove"))
                   for l in lines)
    assert any(l.startswith('[Result "Ann: ') for l in lines)
    assert '[Termination "Move limit"]' in lines
    assert any(l.startswith("1. ") for l in lines)
    assert any(l.startswith("6. ") for l in lines)      # 24 plies, 4 a round


def test_resignation_and_walking_king_appear_in_the_record():
    match = Match()
    match.play(match.legal_moves()[0])      # red
    match.resign(B)                         # blue, on its own turn

    for _ in range(6):
        match.play(match.legal_moves()[0])

    text = format_pgn(match)
    body = [l for l in text.splitlines() if l[:1].isdigit()]
    first = body[0].split(" .. ")

    assert len(first) == 4 and first[1] == "R"
    assert "Unterminated" in text
    # blue's king walks from the next round on, in blue's slot
    assert body[1].split(" .. ")[1].startswith("K")


def test_search_tags_show_depth_budget_and_fallback():
    from foursight.board import Color
    from foursight.pgn import search_tags

    log = [
        (2, Color.BLUE, 30.0, 0.14, {"depth": 2, "budget": 0.51,
                                     "fallback": True}),
        (6, Color.BLUE, 29.9, 0.24, {"depth": 3, "budget": 1.14}),
    ]

    assert search_tags(log) == [
        ("SearchBlue", "2:d2F b0.51 u0.14 r30.0; 6:d3 b1.14 u0.24 r29.9")
    ]
    assert search_tags(None) == []
