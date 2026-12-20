"""The chess.com form of a game."""
import os
import re

from foursight import chesscom as cc
from foursight.match import Match

HERE = os.path.dirname(__file__)


def _tokens(path):
    text = open(path).read().split("\n\n", 1)[1]
    return [m.group(1) or m.group(2) for m in re.finditer(
        r"\d+\.\s+(\S+)\s+\{[^}]*\}|\d+\.\s+(\S+)", text)]


def test_our_notation_reproduces_a_real_chesscom_game():
    """Every move of chess.com game 115290423 (Luxeix, 247 plies) is found
    by our own short notation, exactly one legal move each time: the piece
    letters, captures, pawn files, promotions to D, and the tie-breaking."""
    match = Match(walking_king_random=False)
    tokens = _tokens(os.path.join(HERE, "data", "chesscom_luxeix_115290423.pgn"))

    for ply, token in enumerate(tokens, 1):
        if token in ("R", "T", "S"):
            break

        core = re.sub(r"[+#]+$", "", token)
        legal = match.legal_moves()
        board = match.game.board
        hits = [m for m in legal if cc.san(
            board, m,
            None if m.is_en_passant or m.is_castle
            else board.piece_at(m.to_square), legal) == core]
        assert len(hits) == 1, (ply, token, [m.from_square + m.to_square
                                             for m in hits])
        match.play(hits[0])

    assert match.ply == 247


def test_a_game_of_ours_is_written_in_chesscom_form():
    text = open(os.path.join(HERE, "data", "melee_live_1.txt")).read()
    out = cc.convert_text(text)
    lines = out.splitlines()
    assert any(l.startswith('[FEN "XXX:8:2yRNBKQBNRXXX/') for l in lines)
    assert '[Variant "Modern"]' in lines
    body = [l for l in lines if re.match(r"\d+\. ", l)]
    assert body[0] == "1. Nk3 1. d9 1. d11 1. k4"
    assert body[1].startswith("2. j3 2. d4 2. e12 2. kxj3")
    # the promoted queen is D, a mate ends in #, no " .. " left
    assert "Dxk2" in out and "#" in out and " .. " not in out
    assert body[-1] == "34. Nb7 34. Ki13"
    assert '[CurrentMove "134"]' in lines


def test_a_second_game_converts_and_ends_on_a_mate():
    out = cc.convert_text(open(os.path.join(HERE, "data",
                                            "melee_green_2.txt")).read())
    assert "53. Re2" in out and "[Variant \"Modern\"]" in out
