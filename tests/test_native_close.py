"""NativeGame.close frees the library's game at once (PyPy's collector would
leave it for later) and a second close or the finalizer does nothing."""

import pytest

from foursight import native
from foursight.botspecs import make_factory

pytestmark = pytest.mark.skipif(not native.available(),
                                reason="native library not built")


def test_close_is_idempotent():
    ng = native.NativeGame()
    ng.close()
    assert ng.h is None
    ng.close()
    del ng


def test_player_close_frees_the_native_game():
    bot = make_factory("placement:auto")(1)
    bot._ng = native.NativeGame()
    bot._native_q = 2
    bot.close()
    assert bot._ng is None and bot._native_q is None
