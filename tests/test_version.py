import os

from foursight import version
from foursight.pgn import format_pgn


def test_describe_has_three_parts():
    text = version.describe()
    assert text.count("|") == 2
    assert text.startswith("git ")
    assert " src " in text and " native " in text


def test_source_hash_is_stable_and_short():
    assert version.source_hash() == version.source_hash()
    assert len(version.source_hash()) == 8


def test_commit_override(monkeypatch):
    monkeypatch.setenv("FOURSIGHT_COMMIT", "abc1234")
    assert version._git() == "abc1234"


