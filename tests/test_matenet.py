"""`matenet`: forcing mates of the next player, and the opt-in root bonus."""
import os, sys
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
from foursight import matenet
from foursight.botspecs import make_factory
from blunder_suite import position

TEXT = open(os.path.join(ROOT, "tests", "data", "melee_blue_1.txt")).read()


def _state(game):
    return (game.board.hash, game.turn, len(game.history), dict(game.points))


def test_nets_are_found_and_leave_the_game_unchanged():
    m = position(TEXT, 162)                 # Yellow to move, Green next
    before = _state(m.game)
    nets = matenet.find_nets(m.game, m.turn)
    assert nets and all(k >= 2 for _, k, _ in nets)
    rb = [matenet.robustness(m.game, m.turn, mv, k, t) for mv, k, t in nets]
    assert all(r is not None and 0 <= r <= 1 for r in rb)
    assert _state(m.game) == before


def test_no_net_in_the_opening():
    m = position(TEXT, 8)
    assert matenet.find_nets(m.game, m.turn) == []


def test_matenet_token_lifts_a_net_move_and_changes_nothing_else():
    m = position(TEXT, 162)
    plain = make_factory("placement:auto:nobook:nonative:mt1")(1)
    net = make_factory("placement:auto:nobook:nonative:mt1:matenet")(1)
    assert net.matenet and not plain.matenet
    for b in (plain, net):
        b._prepare(m)
    moves = m.legal_moves()
    a = plain._adjusted(m.game, moves, 2, plain._score_root(m.game, moves, 2))
    c = net._adjusted(m.game, moves, 2, net._score_root(m.game, moves, 2))
    lifted = [i for i, (x, y) in enumerate(zip(a, c)) if y > x + 1e-9]
    assert lifted and net.net_found > 0
    assert all(y >= x - 1e-12 for x, y in zip(a, c))
