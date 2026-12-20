"""The line the user played for Red from ply 141 of melee game 16 replays
legally and scores as the site did: Red 71, Blue 65, Red first."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))

from blunder_suite import position  # noqa: E402
from foursight.pieces import Color  # noqa: E402


def test_the_win_line_scores_71_to_65():
    text = open(os.path.join(HERE, "data", "melee_game_16.txt")).read()
    line = open(os.path.join(HERE, "data", "melee_game_16_win_line.txt")).read()
    moves = [t for row in line.splitlines() if not row.startswith("#")
             for t in row.split()]
    match = position(text, 141)

    for token in moves:
        start, end = re.match(r"([a-n]\d+)([a-n]\d+)", token).groups()
        legal = [m for m in match.legal_moves()
                 if m.from_square == start and m.to_square == end]
        assert legal, token
        match.play(legal[0])

    assert match.over
    assert match.result.points[Color.RED] == 71
    assert match.result.points[Color.BLUE] == 65
    assert match.result.placements[Color.RED] == 1.0
