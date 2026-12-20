"""M4: the `native` spec token, and the native search behind SearchPlayer
gives the same root scores as the Python search (through _root_scores, with
the overlays). Skipped when the library is not built."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402


def test_token_sets_the_flag():
    assert make_factory("placement:auto:native")(1).native
    assert make_factory("placement:auto:nonative")(1).native is False


pytestmark_native = pytest.mark.skipif(
    not native.available(), reason="native library not built")


@pytestmark_native
def test_root_scores_match_python():
    import equiv_check as eq
    import native_check_m3 as m3

    done = 0

    for path, count in list(eq.positions(1, 5))[:4]:
        made = m3.setup(path, count)

        if made is None:
            continue

        bot, match, game, moves = made
        nb = make_factory("placement:auto:native")(1)
        nb._prepare(match)
        nb._native_sync(game)
        assert nb._native_q is not None
        assert nb._root_scores(game, moves, 2) == bot._root_scores(
            game, moves, 2)
        done += 1

    assert done >= 2


@pytestmark_native
def test_unsupported_settings_fall_back_to_python():
    import equiv_check as eq
    import native_check_m3 as m3

    path, count = next(iter(eq.positions(1, 5)))
    _, match, game, _ = m3.setup(path, count)
    nb = make_factory("placement:auto:native:cheap")(1)
    nb._prepare(match)
    nb._native_sync(game)

    assert nb._native_q is None


def test_native_is_the_default_for_timed_placement():
    assert make_factory("placement:auto")(1).native == "auto"
    assert make_factory("placement:auto:native")(1).native is True
    assert make_factory("placement:auto:nonative")(1).native is False
    assert make_factory("placement:2")(1).native is False


def test_rating_migration_names():
    import migrate_ratings_native as mig

    assert mig.new_name("placement:auto") == "placement:auto:nonative"
    assert mig.new_name("placement:auto:native") == "placement:auto"
    assert mig.new_name("placement:auto:bud1:native") == "placement:auto:bud1"
    assert mig.new_name("placement:auto:bud1") == "placement:auto:bud1:nonative"
    assert mig.new_name("random") == "random"
