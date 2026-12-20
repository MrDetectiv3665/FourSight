"""M2 of the native core agrees with Python: the placement evaluation (bit for
bit), exchange loss, the blunder tests, most_threatened, the tiered move
order and the quick capture order. Skipped when the library is not built:
cd native && cargo build --release"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from foursight import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native library not built")

import native_check_m2 as m2  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_evaluation_tactics_and_ordering_match_python():
    files = [os.path.join(ROOT, "data", "games", "game_100702352.txt")]
    counts, bad = m2.run(files, stride=6)

    assert bad == 0
    assert counts["evals"] > 100
    assert counts["ordered_moves"] > 500
