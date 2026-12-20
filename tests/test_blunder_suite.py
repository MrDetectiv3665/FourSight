import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import blunder_suite as bs  # noqa: E402
from foursight.pieces import Color  # noqa: E402

GAME = os.path.join(ROOT, "tests", "data", "melee_game_3.txt")


def test_position_stops_at_the_ply_with_the_right_player():
    text = open(GAME, encoding="utf-8").read()
    m = bs.position(text, 224)
    assert len(m.game.history) == 224
    assert m.turn is Color.RED


def test_key_of_reads_the_csv_text():
    assert bs.key_of("(12, 45, None)") == (12, 45, None)
    assert bs.key_of("((1, 2), (3, 4), None)") == ((1, 2), (3, 4), None)


def test_build_skips_position_events_and_small_regrets(tmp_path):
    csv_path = tmp_path / "e_events.csv"
    head = ("game,color,ply,final_place,before,after,drop,d_best,d_played,regret,kind,mechanism,"
            "pressure,best_move,played_move,better_move_does,played_kind\n")
    rows = [
        "melee_game_3.txt,RED,224,2,1,1,0,0,0,0.36,move,other,0,(1;2),(3;4),capture forgone,ROOK\n",
        "melee_game_3.txt,RED,100,2,1,1,0,0,0,0.05,position,other,0,(1;2),(3;4),same,ROOK\n",
        "melee_game_3.txt,RED,120,2,1,1,0,0,0,0.10,unclear,other,0,(1;2),(3;4),same,ROOK\n",
    ]
    csv_path.write_text(head + "".join(rows))

    class A:
        events = [str(csv_path)]
        games = [os.path.join(ROOT, "tests", "data")]
        min_regret = 0.2
        out = str(tmp_path / "suite.json")

    bs.build(A)
    cases = json.load(open(A.out))
    assert [c["ply"] for c in cases] == [224]
