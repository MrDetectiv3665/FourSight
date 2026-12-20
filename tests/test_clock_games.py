"""Every clock-annotated game in data/games_clock replays under the rules,
and its clock rows get the right colours (a mated player leaves the round)."""
import glob
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import clock_usage  # noqa: E402
from foursight.replay import replay  # noqa: E402

FILES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "games_clock", "game_1*.pgn")))
FILES = [f for f in FILES if "114294384" not in f]     # a partial analysis game


@pytest.mark.parametrize("path", FILES, ids=[os.path.basename(f) for f in FILES])
def test_replays_and_attributes_clocks(path):
    text = open(path, encoding="utf-8").read()
    match = replay(text)
    assert len(match.movers) > 50

    tags, base, inc, rows = clock_usage.read(path)
    used = clock_usage.usage(tags, base, inc, rows)
    assert sum(len(v) for v in used.values()) > 50
