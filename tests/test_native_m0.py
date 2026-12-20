"""The native core agrees with the Python rules (skipped when the library
is not built: cd native && cargo build --release)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from foursight import native  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native library not built")

import native_check as nc  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
GAME = os.path.join(ROOT, "data", "games", "game_93127436.txt")


def test_legal_moves_and_perft_match_python():
    positions = perfts = 0

    for ply, match in nc.replay(GAME):
        game = match.game

        for color in set(game.active_players) | set(game.walking):
            want = nc.python_legal(game, color)
            got, _ = native.legal_moves(game, color)
            assert want == got, (ply, color)

        positions += 1

        if ply % 30 == 0 and match.turn in game.active_players:
            acc = [0]
            assert nc.python_perft(game, 2, acc) == native.perft(game, 2)[0]
            assert acc[0] == native.perft(game, 2)[1]
            perfts += 1

    assert positions > 100 and perfts >= 3


def test_game_has_castling_en_passant_and_promotion():
    seen = set()

    for ply, match in nc.replay(GAME):
        game = match.game

        for color in game.active_players:
            for move in native.legal_moves(game, color)[0]:
                if move[2]:
                    seen.add("promotion")
                if move[3]:
                    seen.add("castle")
                if move[4]:
                    seen.add("ep")

    assert seen == {"promotion", "castle", "ep"}
