"""Spec `exactend`: a finished game is scored by the final ranking, in the
native search too, so a mate that wins the game is seen as a win."""
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))

from blunder_suite import position  # noqa: E402
from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402

TEXT = open(os.path.join(HERE, "data", "melee_game_16.txt")).read()
LINE = [row for row in open(
    os.path.join(HERE, "data", "melee_game_16_win_line.txt"))
    if not row.startswith("#")][0].split()


def _before_the_mate():
    match = position(TEXT, 141)

    for token in LINE[:-1]:
        start, end = re.match(r"([a-n]\d+)([a-n]\d+)", token).groups()
        match.play([m for m in match.legal_moves()
                    if m.from_square == start and m.to_square == end][0])

    return match


def test_the_mate_in_one_is_played_with_exactend():
    # without it the mate scores like any quiet move (a soft 1.1 places)
    for spec in ("placement:auto:nobook:mt1:exactend",
                 "placement:auto:nobook:mt1:exactend:nonative"):
        match = _before_the_mate()
        move = make_factory(spec)(1).choose(match, None).action
        assert (move.from_square, move.to_square) == ("e5", "c7"), spec


@pytest.mark.skipif(not native.available()
                    or not hasattr(native.load(), "fs_set_exact_end"),
                    reason="native library without exactend")
def test_native_and_python_agree_with_exactend():
    scores = []

    for spec in ("placement:auto:nobook:exactend",
                 "placement:auto:nobook:exactend:nonative"):
        match = _before_the_mate()
        bot = make_factory(spec)(1)
        bot._prepare(match)
        game = match.game

        if "nonative" not in spec:
            bot._native_sync(game)

        scores.append(bot._score_root(game, match.legal_moves(), 3))

    assert scores[0] == scores[1]
