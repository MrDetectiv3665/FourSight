import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from foursight.pieces import Color  # noqa: E402
from foursight.replay import replay  # noqa: E402


def test_melee_game_16_replays_with_the_recorded_points():
    text = open(os.path.join(ROOT, "tests", "data", "melee_game_16.txt"), encoding="utf-8").read()
    body = "\n".join(line for line in text.splitlines() if line[:1].isdigit())
    match = replay(body)
    assert len(match.game.history) == 225
    assert match.over
    assert {c: match.points[c] for c in Color} == {
        Color.RED: 32, Color.BLUE: 101, Color.YELLOW: 13, Color.GREEN: 22}
