"""vary (random choice among near-equal opening moves) and fastopen."""
import time

from foursight import botspecs
from foursight.arena import ClockInfo
from foursight.match import Match
from foursight.pieces import Color


def _player(spec):
    return botspecs.make_factory(spec)(0)


def test_tokens_parse():
    p = _player("placement:auto:vary:fastopen:crit")
    assert p.vary and p.fastopen and p.crit
    q = _player("placement:auto")
    assert not q.vary and not q.fastopen


def test_vary_diverges_in_the_opening():
    match = Match(walking_king_random=False)
    picks = set()

    for _ in range(6):
        p = _player("placement:auto:nobook:exactend:noclaim:vary:mt0.3")
        d = p.choose(match, None)
        picks.add((d.action.from_square, d.action.to_square))

    assert len(picks) >= 2


def test_without_vary_the_opening_is_repeatable():
    match = Match(walking_king_random=False)
    picks = set()

    for _ in range(3):
        p = _player("placement:auto:nobook:exactend:noclaim:mt0.3:nonative")
        d = p.choose(match, None)
        picks.add((d.action.from_square, d.action.to_square))

    assert len(picks) == 1


def test_fastopen_caps_a_quiet_opening_move_on_a_clock():
    match = Match(walking_king_random=False)
    p = _player("placement:auto:nobook:exactend:noclaim:mind5:fastopen")
    info = ClockInfo({c: 60.0 for c in Color}, 7.0)
    began = time.perf_counter()
    p.choose(match, info)
    spent = time.perf_counter() - began

    assert p.last_search["budget"] <= 2.5 + 1e-9
    assert spent < 6.0


def test_fastopen_does_not_apply_to_a_capture_position():
    p = _player("placement:auto:fastopen")
    match = Match(walking_king_random=False)
    # an opening position: nothing to take
    assert p._quiet_opening(match.game, match.legal_moves(), 4)
    # late in the game it never applies
    assert not p._quiet_opening(match.game, match.legal_moves(), 40)


def test_bookvary_draws_strong_players_first_moves():
    from collections import Counter

    match = Match(walking_king_random=False)
    seen = Counter()

    for _ in range(40):
        p = _player("placement:auto:nobook:exactend:noclaim:mt0.15:bookvary")
        d = p.choose(match, None)
        seen[(d.action.from_square, d.action.to_square)] += 1

    pawns = {"h2h3", "f2f3", "k2k4", "g2g4", "f2f4", "h2h4", "e1f3"}
    played = {a + b for a, b in seen}
    assert played <= pawns | {"g2g3", "j2j3", "h2h4", "d2d4"}, played
    assert len(played) >= 2
    assert seen[("h2", "h3")] >= 10               # about half of strong first moves


def test_bookvary_leaves_a_capture_position_to_the_search():
    from foursight.replay import replay

    text = open("tests/data/melee_blue_3_start.txt").read()
    body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())
    match = replay(body)
    p = _player("placement:auto:nobook:exactend:noclaim:mt0.5:bookvary")
    # a recapture is available: the book never decides
    d = p.choose(match, None)
    assert d.action.to_square == "c4"
