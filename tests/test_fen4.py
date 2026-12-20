import os

import pytest

from foursight.fen4 import book_positions, match_from_fen4
from foursight.match import TURN_ORDER

CLASSIC = ("R-0,0,0,0-1,1,1,1-1,1,1,1-0,0,0,0-0-3,yR,yN,yB,yK,yQ,yB,yN,yR,3/"
           "3,yP,yP,yP,yP,yP,yP,yP,yP,3/14/bR,bP,10,gP,gR/bN,bP,10,gP,gN/"
           "bB,bP,10,gP,gB/bK,bP,10,gP,gQ/bQ,bP,10,gP,gK/bB,bP,10,gP,gB/"
           "bN,bP,10,gP,gN/bR,bP,10,gP,gR/14/3,rP,rP,rP,rP,rP,rP,rP,rP,3/"
           "3,rR,rN,rB,rQ,rK,rB,rN,rR,3")


def test_start_position_reads_as_a_full_game():
    m = match_from_fen4(CLASSIC)
    assert len(list(m.game.board.pieces())) == 64
    assert m.turn is TURN_ORDER[0]
    assert len(m.game.active_players) == 4
    assert len(m.legal_moves()) == 20


def test_dead_pieces_are_refused():
    with pytest.raises(ValueError):
        match_from_fen4(CLASSIC.replace("yR,yN,yB", "dyR,yN,yB", 1))


def test_book_start_plays_a_move():
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "books", "book-ffa20k-modern.txt")
    positions = book_positions(path)
    assert len(positions) > 3000
    for name, fen in positions[:20]:
        m = match_from_fen4(fen)
        assert m.legal_moves()
        m.play(m.legal_moves()[0])
