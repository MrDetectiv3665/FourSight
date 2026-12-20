import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import clock_usage as cu  # noqa: E402

GAME = os.path.join(os.path.dirname(__file__), "data", "clock_game_114294384.txt")


def test_first_moves_match_the_ts_stamps():
    tags, base, inc, rows = cu.read(GAME)
    used = cu.usage(tags, base, inc, rows)

    assert (base, inc) == (60.0, 7.0)
    # Red's first move: ts 3060 ms from the start; Blue's: 5423 - 3060
    assert abs(used["Red"][0][1] - 3.06) < 0.01
    assert abs(used["Blue"][0][1] - 2.363) < 0.01
    # Yellow played seven moves without using any clock, then flagged
    assert [round(u) for _, u, _, _ in used["Yellow"]] == [0] * 7
    assert len(used["Green"]) == 29
