"""Beam schedules run in the library and agree with the Python search."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "tools"))

from foursight import native  # noqa: E402

pytestmark = pytest.mark.skipif(not native.available(),
                                reason="native library not built")


def test_library_has_schedule():
    assert native._has_schedule()


@pytest.mark.parametrize("spec", [
    "placement:auto:sched6-4-3", "placement:auto:sched6-5-3-3",
    "placement:auto:beam6"])
def test_schedule_matches_python_node_for_node(spec, monkeypatch):
    import native_check_m3 as m3

    monkeypatch.setattr(m3, "SPEC", spec)
    n, nodes, bad = m3.run(depth=3, per_phase=1)

    assert n >= 3 and nodes > 0      # none skipped: native really searched
    assert bad == 0


def test_schedule_changes_the_tree(monkeypatch):
    import native_check_m3 as m3

    counts = []

    for spec in ("placement:auto:beam6", "placement:auto:sched6-4-3"):
        monkeypatch.setattr(m3, "SPEC", spec)
        counts.append(m3.run(depth=3, per_phase=1)[1])

    assert counts[1] < counts[0]
