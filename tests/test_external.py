"""The Tetrarch adapter (foursight/external.py): spec parsing always; one real
engine call only when TETRARCH_DIR points at an unpacked, built Tetrarch."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from foursight.botspecs import make_factory  # noqa: E402


def test_spec_parses_without_the_engine():
    p = make_factory("tetrarch:mt250")(1)
    assert p.name == "Tetrarch" and p.limit == "go movetime 250"
    assert make_factory("tetrarch:nodes5000")(1).limit == "go nodes 5000"
    assert make_factory("tetrarch")(1).limit is None


@pytest.mark.skipif(not os.environ.get("TETRARCH_DIR"), reason="TETRARCH_DIR not set")
def test_one_move_is_legal_in_our_game():
    from foursight.match import Match, move_key
    p = make_factory("tetrarch:mt200")(1)
    m = Match(walking_king_random=False)

    try:
        d = p.choose(m, None)
        assert move_key(d.action) in {move_key(x) for x in m.legal_moves()}
        assert not p.rule_notes
    finally:
        p.close()


class _Stop(Exception):
    pass


def _match_at(path, plies):
    from foursight.replay import replay
    from foursight.match import Match

    match = Match(walking_king_random=False)

    def on_entry(number, entry, m):
        if len(m.game.history) >= plies:
            raise _Stop

    try:
        replay(open(path).read(), match, on_entry)
    except _Stop:
        pass

    return match


@pytest.mark.skipif(not os.environ.get("TETRARCH_DIR"), reason="TETRARCH_DIR not set")
@pytest.mark.parametrize("name, plies", [("tetrarch_early_mate_game7.txt", 120)])
def test_tetrarch_is_put_back_on_our_position_after_an_early_mate(name, plies):
    """We count a checkmate when the mating move is played; Tetrarch only at the
    mated seat's turn. In this game a move in between frees Blue's king for
    Tetrarch (a different seat to move), so the adapter must rebuild Tetrarch's
    position from ours and still answer with a legal move."""
    from foursight.match import move_key

    match = _match_at(os.path.join(ROOT, "tests", "data", name), plies)
    p = make_factory("tetrarch:mt200")(1)

    try:
        d = p.choose(match, None)
        assert move_key(d.action) in {move_key(x) for x in match.legal_moves()}
        assert p.resyncs >= 1 and not p.broken
    finally:
        p.close()
