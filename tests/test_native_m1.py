"""M1 of the native core agrees with the Python game rules (points, mates,
walking kings, 50-move counter, claims, draws). Skipped when the library is
not built: cd native && cargo build --release"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from foursight import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native library not built")

import native_check_m1 as m1  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_rules_match_python():
    # a game with checkmates, walking kings and a claimed win
    files = [os.path.join(ROOT, "data", "games", "game_100702352.txt")]
    counts, bad = m1.run(files, stride=3, tail=10)

    assert bad == 0
    assert counts["moves"] > 1000
    assert counts["mates"] > 0
