"""The 2026-12 record: algebraic moves with ordinary disambiguation, no
from-square and no " .. ", comments with the clock, `T&K` / `R&K`."""

import os

from foursight.replay import entries, replay

GAME = os.path.join(os.path.dirname(__file__), "data", "clock_game_114294384.txt")

SNIPPET = """1. Ni3 Nc9 Nf12 Nl9
2. g3 c7+ Ni12 l4
3. Neg2"""


def test_entries_of_both_notations():
    assert entries(SNIPPET) == ["Ni3", "Nc9", "Nf12", "Nl9", "g3", "c7+",
                                "Ni12", "l4", "Neg2"]
    assert entries("1. h2-h3 .. b9-c9 .. e13-e12 .. m6-l6") == [
        "h2-h3", "b9-c9", "e13-e12", "m6-l6"]
    assert entries("1. h4 {[%clk 0:01:03.9] [%ts 3060]} 1. d7 {[%clk 0:01:04.6] [%ts 5423]}") == ["h4", "d7"]
    assert entries("8. T&Kd14 {[%clk 0:00:00] [%ts 1]}\n30:b. R 1-2-0-3") == ["Kd14T", "R"]
    assert entries("23. R&Kh1") == ["Kh1R"]


def test_disambiguation_picks_the_knight_from_the_e_file():
    match = replay(SNIPPET)
    board = match.game.board
    from_e1 = [p for p in board.pieces_of_color(match.game.active_players[0])]

    assert match.game.history[-1].move.from_square == "e1"
    assert match.game.history[-1].move.to_square == "g2"
    assert from_e1


def test_a_whole_game_with_clocks_replays():
    text = open(GAME, encoding="utf-8").read()
    played = entries(text)
    assert len(played) == 117 and played[-1] == "R"
    # the first 118 entries are legal moves here (the walking kings included)
    match = replay(" .. ".join(played[:-1]))
    assert {c.name for c in match.walking} == {"RED", "YELLOW"}
