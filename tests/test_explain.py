import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_explain_shows_worst_reply_for_melee_ply21():
    game = os.path.join(HERE, "data", "unmatched", "game_melee_foursight_1.txt")
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "tools", "explain.py"), game,
         "--ply", "21", "--top", "2"],
        capture_output=True, text=True, timeout=300).stdout
    assert "Worst reply to k2-k3: GRE Ql9xRd1 (takes 5)" in out
    assert "The engine would play f2-f3" in out


def test_explain_why_table_ply45_marks_scored_and_unscored_parts():
    game = os.path.join(HERE, "data", "unmatched", "game_melee_foursight_1.txt")
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "tools", "explain.py"), game,
         "--ply", "45", "--top", "2"],
        capture_output=True, text=True, timeout=300).stdout
    assert "[eval] my material" in out
    assert "[not scored] my pieces exposed" in out
    assert "Biggest part:" in out
    assert "Bf1xc4" in out


def test_explain_survey_runs_on_a_folder_and_reports_groups(tmp_path):
    import shutil

    shutil.copy(os.path.join(HERE, "data", "arena_games", "arena_233.txt"),
                tmp_path / "arena_233.txt")
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "tools", "explain_survey.py"),
         str(tmp_path), "--worst", "3"],
        capture_output=True, text=True, timeout=600).stdout
    assert "moves by placement bots" in out
    assert "avoidable" in out
    assert "Free captures that were not taken" in out


def test_explain_survey_diagnose_reports_engine_choice(tmp_path):
    import shutil

    shutil.copy(os.path.join(HERE, "data", "arena_games", "arena_233.txt"),
                tmp_path / "arena_233.txt")
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "tools", "explain_survey.py"),
         str(tmp_path), "--diagnose", "--group", "without", "--worst", "2"],
        capture_output=True, text=True, timeout=600).stdout
    assert "Diagnosis of" in out
    assert "the engine plays the same move in" in out


def test_explain_spec_option_uses_the_bots_own_settings():
    game = os.path.join(HERE, "data", "unmatched", "game_melee_foursight_1.txt")
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "tools", "explain.py"), game,
         "--ply", "21", "--top", "2", "--spec", "placement:auto:mat1.4:temp17"],
        capture_output=True, text=True, timeout=300).stdout
    assert "settings of placement:auto:mat1.4:temp17" in out
    assert "Candidates" in out
