"""
Tests for where tools/arena.py keeps its files (next_number, Summary).

Run from the project root:  python -m pytest tests/test_arena_folders.py -v
"""

import importlib.util
import os

SPEC = importlib.util.spec_from_file_location(
    "arena_tool",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools", "arena.py"),
)
arena_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(arena_tool)


def test_the_first_arena_is_number_one(tmp_path):
    assert arena_tool.next_number(str(tmp_path), "arena") == 1


def test_the_number_follows_games_folders_and_summaries(tmp_path):
    (tmp_path / "games_arena_3").mkdir()
    (tmp_path / "arena_summaries").mkdir()
    (tmp_path / "arena_summaries" / "arena_5_summary.txt").write_text("x")

    assert arena_tool.next_number(str(tmp_path), "arena") == 6


def test_a_games_folder_alone_still_counts(tmp_path):
    (tmp_path / "games_arena_1").mkdir()

    assert arena_tool.next_number(str(tmp_path), "arena") == 2


def test_brackets_are_numbered_apart_from_arenas(tmp_path):
    (tmp_path / "games_arena_4").mkdir()
    (tmp_path / "games_bracket_2").mkdir()

    assert arena_tool.next_number(str(tmp_path), "bracket") == 3
    assert arena_tool.next_number(str(tmp_path), "arena") == 5


def test_other_names_are_ignored(tmp_path):
    (tmp_path / "games_arena_old").mkdir()
    (tmp_path / "notes").mkdir()

    assert arena_tool.next_number(str(tmp_path), "arena") == 1


def test_summary_prints_and_writes_each_line(tmp_path, capsys):
    path = tmp_path / "arena_summaries" / "arena_1_summary.txt"
    summary = arena_tool.Summary(str(path))
    summary.say("game 1: claim_win")
    summary.say()

    assert path.read_text() == "game 1: claim_win\n\n"
    assert "game 1: claim_win" in capsys.readouterr().out
    summary.close()
