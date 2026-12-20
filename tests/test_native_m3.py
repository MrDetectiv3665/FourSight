"""M3 of the native core agrees with Python: the root scores of a search
(placement:auto) and every search statistic (nodes, evaluations, TT hits and
stores, prunes, depth) are identical at depth 2. Skipped when the library is
not built: cd native && cargo build --release"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from foursight import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native library not built")

import native_check_m3 as m3  # noqa: E402


def test_search_matches_python():
    n, nodes, bad = m3.run(depth=2, per_phase=2)

    assert bad == 0
    assert n >= 6
    assert nodes > 1000
