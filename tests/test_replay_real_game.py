"""
Replaying a real chess.com game (a flag with T, a walking king moved by hand,
a stalemate S, double checks of walking kings) and getting its final points.

Run from the project root:  python -m pytest tests/test_replay_real_game.py -v
"""

from foursight.pieces import Color
from foursight.replay import replay

GAME = """
1. h2-h4 .. b7-d7 .. g13-g12 .. m8-k8
2. i2-i4 .. b9-d9 .. d13-d11 .. Bn9xi4
3. f2-f4 .. b11-c11 .. Qh14-f12 .. m6-l6+
4. Kh1-h2 .. Na5-c4 .. Qf12xf4+ .. m7-l7
5. Kh2-i3 .. Na10-c9 .. Qf4-f9 .. Bi4-h5
6. Ki3-j4T .. Nc9xd11 .. Rd14xNd11 .. Kn8-m8T
7. Kj4-i5 .. Nc4-e5 .. Rd11xd9 .. Km8-n8
8. Ki5-j6 .. c11-d11 .. Qf9xm9++ .. Kn8xQn7
9. Kj6-j5 .. b10-d10 .. Bf14-h12 .. S
10. Kj5-k4 .. Ra11-a10 .. Qm9-e9
11. Kk4-l4 .. Ra10-b10 .. Qe9xb6+#
"""


def test_the_final_points_are_those_of_the_real_game():
    match = replay(GAME)

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 0, "BLUE": 11, "YELLOW": 56, "GREEN": 1,
    }
    assert match.over


def test_a_double_check_of_walking_kings_scores_nothing():
    # Qf9xm9++ at move 8 checks the kings of Red and Green, who had both
    # run out of time: only active players count, as on chess.com.
    seen = {}

    def note(number, entry, match):
        if entry.startswith("Qf9xm9"):
            seen["points"] = match.points[Color.YELLOW]
            seen["walking"] = {c.name for c in match.walking}

    replay(GAME, on_entry=note)

    assert seen["walking"] == {"RED", "GREEN"}
    assert seen["points"] == 5          # 1 + 3 + 1: nothing for the checks


def _real(name):
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", "games", name)
    text = open(path, encoding="utf-8").read()
    lines = [l for l in text.split("\n") if l[:1].isdigit()]
    return replay("\n".join(lines))


def test_real_game_111628816_final_points():
    # a lone "T": Red timed out with no king move, so the walk starts next round
    match = _real("game_111628816.txt")

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 43, "BLUE": 59, "YELLOW": 67, "GREEN": 9,
    }


def test_real_game_111919199_final_points():
    # walking-king mate worth 20, discovered checks, and the end by
    # insufficient material (+10 for the survivor and the walking king)
    match = _real("game_111919199.txt")

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 51, "BLUE": 27, "YELLOW": 67, "GREEN": 84,
    }
    assert match.result.reason == "insufficient_material"


def test_real_game_111919199_is_still_running_before_its_last_entry():
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", "games", "game_111919199.txt")
    lines = [l for l in open(path, encoding="utf-8").read().split("\n")
             if l[:1].isdigit()]
    match = replay("\n".join(lines[:-1]))

    assert not match.over


def test_real_game_111804827_final_points():
    # Yellow timed out last with Blue left on a lone king: Blue gets the
    # draw 10 plus 20 for Green's earlier walking king ("Blue +30, Yellow +10")
    match = _real("game_111804827.txt")

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 13, "BLUE": 72, "YELLOW": 71, "GREEN": 44,
    }


def test_real_game_111987631_final_points():
    match = _real("game_111987631.txt")

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 45, "BLUE": 43, "YELLOW": 34, "GREEN": 0,
    }


def test_real_game_112545590_final_points():
    match = _real("game_112545590.txt")

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 57, "BLUE": 6, "YELLOW": 101, "GREEN": 18,
    }


def test_real_game_112593760_final_points():
    # a king timing out on its own turn (T), dead-queen promotions, a long
    # walking-king phase and a mate by a walking king's capture
    match = _real("game_112593760.txt")

    assert {c.name: p for c, p in match.points.items()} == {
        "RED": 80, "BLUE": 26, "YELLOW": 11, "GREEN": 77,
    }
