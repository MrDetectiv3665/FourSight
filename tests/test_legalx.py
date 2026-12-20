"""`legalx`: exchanges count only captures a side can legally make (not a
pinned piece off its line, not a side in check that the capture does not
save, not a king into an attacked square)."""

import glob
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))

from foursight import native  # noqa: E402
from foursight.blunders import exchange_loss, is_obvious_blunder  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.replay import replay  # noqa: E402


class _Stop(Exception):
    pass


def _melee_position(plies):
    text = open(os.path.join(HERE, "tests", "data", "melee_game_3.txt")).read()
    match = Match(walking_king_random=False)

    def cb(n, e, m):
        if len(m.game.history) >= plies:
            raise _Stop

    try:
        replay(text, match, cb)
    except _Stop:
        pass

    return match


def test_token_sets_the_flag_and_default_is_off():
    assert make_factory("placement:auto:legalx")(1).legal_exchange is True
    assert make_factory("placement:auto")(1).legal_exchange is False


def test_a_queen_takes_free_when_the_recapturer_is_in_check():
    # melee game 3, ply 158: Red is in check and cannot take on j7 with the
    # knight, so Qi8xj7 wins a pawn for nothing. The static exchange used to
    # call it a blunder (queen for pawn) and the search pruned it.
    match = _melee_position(158)
    game = match.game
    game.prune_blunders = True
    move = next(m for m in match.legal_moves()
                if m.from_square == "i8" and m.to_square == "j7")
    verdicts = {}

    for flag in (False, True):
        game.legal_exchange = flag
        game.make_move(move)

        try:
            verdicts[flag] = (is_obvious_blunder(game, move),
                              exchange_loss(game, "j7", move.piece,
                                            move.piece.color))
        finally:
            game.undo_move()

    assert verdicts[False] == (True, 9)
    assert verdicts[True] == (False, 0)


@pytest.mark.skipif(not native.available(), reason="native library not built")
def test_native_matches_python_over_real_positions():
    from native_check_m1 import as_search_game, replay_n

    checked = changed = 0

    for path in sorted(glob.glob(os.path.join(HERE, "data", "games",
                                              "game_*.txt")))[:8]:
        for ply, _total, match in replay_n(path):
            if ply % 3 or match.over or match.walking:
                continue

            game = as_search_game(match)
            game.legal_exchange = True
            ng = native.NativeGame(game)
            ng.sync(game)

            try:
                for piece in list(game.board.pieces()):
                    if piece.zombie or piece.type.name == "KING":
                        continue

                    game.legal_exchange = True
                    got = exchange_loss(game, piece.square, piece, piece.color)
                    game.legal_exchange = False
                    old = exchange_loss(game, piece.square, piece, piece.color)
                    game.legal_exchange = True
                    assert ng.exchange_loss(piece.square) == got
                    checked += 1
                    changed += got != old
            finally:
                ng.close()

    assert checked > 1000
    assert changed > 0
