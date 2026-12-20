"""Opponent-model search (spec token `oppm`): the native reply primitive agrees
with the normal search when the reply distribution is one-hot on the replier's
best move, the flag is off by default and a rescoring player plays legal moves."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from foursight import match as M, native  # noqa: E402
from foursight.arena import SearchPlayer  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import move_key  # noqa: E402
from foursight.ordering import order_tiered  # noqa: E402
from foursight.pieces import Color  # noqa: E402
from foursight.replay import replay  # noqa: E402
from foursight.rules import generate_all_legal_moves  # noqa: E402

GAME = os.path.join(ROOT, "data", "games", "game_100735624.txt")
ORDER = [Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN]

needs = pytest.mark.skipif(
    not (native.available() and os.path.exists(GAME)),
    reason="needs the native library and the game file")


def _positions(plies, action):
    original = M.Match.play
    text = open(GAME, encoding="utf-8").read()

    def play(self, move):
        if self.ply in plies and not self.over and self.turn not in self.walking:
            action(self)

        return original(self, move)

    M.Match.play = play

    try:
        replay(text)
    finally:
        M.Match.play = original


def _next(game, mover):
    i = ORDER.index(mover)

    for s in range(1, 5):
        c = ORDER[(i + s) % 4]

        if c in game.active_players:
            return c


def test_flag_is_off_by_default():
    assert make_factory("placement:auto")(1).oppm is False
    assert make_factory("placement:auto:oppm")(1).oppm is True


@needs
def test_one_hot_reply_reproduces_the_max_n_score():
    checked = []

    def action(match):
        bot = make_factory("placement:auto:nobook")(1)
        bot._prepare(match)
        game = match.game
        game.root_color = game.turn
        game.root_ply = len(game.history)
        moves = sorted(match.legal_moves(), key=move_key)
        order_tiered(game, moves)
        bot._native_sync(game)

        if bot._native_q is None or not bot._ng.has_reply_values():
            return

        D = 3
        scores = bot._score_root(game, moves, D)
        me = game.turn
        mi = ORDER.index(me)

        for m, sc in zip(moves[:12], scores[:12]):
            if sc == float("-inf"):
                continue

            packed = bot._ng.pack(m)
            game.make_move(m)
            nxt = _next(game, me)
            replies = list(generate_all_legal_moves(game, nxt))
            order_tiered(game, replies)
            vals = bot._ng.reply_values(packed, replies[:8], D - 2)
            game.undo_move()

            if vals is None:
                continue

            ni = ORDER.index(nxt)
            best = max(vals, key=lambda t: t[0][ni])
            assert abs(best[0][mi] - sc) < 1e-9
            checked.append(1)

    _positions({60, 140}, action)
    assert checked


@needs
def test_rescoring_player_plays_a_legal_move_and_counts():
    seen = []

    def action(match):
        bot = SearchPlayer(3, 1, evaluator="placement", qdepth=2, tiered=True,
                           beam=8, native=True, oppm=True, savethreat=True)
        decision = bot.choose(match, None)
        legal = {move_key(m) for m in match.legal_moves()}
        assert move_key(decision.action) in legal
        seen.append((bot.oppm_calls, bot.oppm_fallbacks))

    _positions({80}, action)
    assert seen and seen[0][0] + seen[0][1] == 1
