"""A tool run must not compare a fast native search with a slow Python one
because the library on the machine is older than the spec."""
import pytest

from foursight import native


class _OldLibrary:
    """A library with none of the newer setters."""


def test_missing_tokens_are_named(monkeypatch):
    monkeypatch.setattr(native, "load", lambda: _OldLibrary())
    assert native.missing_for_spec("placement:auto:mt1") == []
    assert native.missing_for_spec(
        "placement:auto:mt1:pawnadv:exactend") == ["exactend", "pawnadv"]
    assert native.missing_for_spec("placement:auto:pawnadv0.5") == ["pawnadv"]


def test_a_stale_library_stops_the_run(monkeypatch):
    monkeypatch.setattr(native, "load", lambda: _OldLibrary())

    with pytest.raises(SystemExit) as stop:
        native.require_current_library(["placement:auto", "placement:auto:noclaim"])

    assert "cargo build --release" in str(stop.value)
    # an explicit override only warns
    native.require_current_library(["placement:auto:noclaim"], allow=True)


def test_the_built_library_has_everything(monkeypatch):
    if not native.available():
        pytest.skip("no native library")

    assert native.missing_for_spec(
        "placement:auto:exactend:pawnadv:noclaim:legalx") == []
