"""Rules the server changed over time, read off real games."""
import os

from foursight.replay import replay

HERE = os.path.dirname(__file__)


def _game(name):
    return open(os.path.join(HERE, "data", name), encoding="utf-8").read()


def test_king_and_knight_play_on_after_2026_11_23():
    # 113236425: Red K+N against Blue's king; the old rule drew at once
    match = replay(_game("game_walking_lone_knight.txt"))
    assert match.over
    assert [match.points[c] for c in sorted(match.points, key=lambda c: c.value)][:2] == [60, 90]


def test_old_games_keep_the_draw():
    text = _game("game_walking_lone_knight.txt").replace("2026.11.23", "2026.11.01")
    try:
        replay(text)
    except ValueError:
        pass
    else:
        raise AssertionError("the pre-change rule should end this game early")


def test_resignation_names_its_colour():
    # 114294384: "30:b. R" is Blue's resignation, though Red's walking king
    # (no entry in the record) was next in turn
    match = replay(_game("game_resign_out_of_turn.txt"))
    assert match.over
    assert match.points[sorted(match.points, key=lambda c: c.value)[3]] == 99