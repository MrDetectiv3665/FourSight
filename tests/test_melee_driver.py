"""The Melee driver against a simulated site (no network)."""
import random

import pytest

from foursight import melee_site as ms
from foursight.botspecs import make_factory
from foursight.match import Match
from foursight.melee_driver import Desync, LiveGame
from foursight.pieces import Color

SEATS = [Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN]


class FakeSite:
    """What chess-melee.com shows: a board turned so that our seat is at the
    bottom, a move feed, and click-to-move with the legal targets marked."""

    def __init__(self, me, seed=0, refuse=False):
        self.me = me
        self.rotation = SEATS.index(me)          # one quarter turn per seat
        self.m = Match(walking_king_random=True)
        self.rng = random.Random(seed)
        self.sel = None
        self.refuse = refuse
        self.moves = []

    def _targets(self):
        if self.sel is None:
            return []
        return [self._cell(m.to_square) for m in self.m.legal_moves()
                if m.from_square == self.sel]

    def _cell(self, square):
        return ms.xy_to_cell(*ms.square_to_xy(square), self.rotation)

    def _bots(self):
        if not self.m.over and self.m.turn is not self.me:
            move = self.rng.choice(self.m.legal_moves())
            self.moves.append(move.from_square + move.to_square)
            self.m.play(move)

    def state(self):
        self._bots()
        pieces = [dict(camp=p.color.name.lower(), alive=True, promoted=p.promoted,
                       ligne=self._cell(p.square)[0], colonne=self._cell(p.square)[1])
                  for p in self.m.game.board.pieces()
                  if p.square is not None and not p.zombie and p.is_active()]
        seats = [dict(camp=c.name.lower(), trait=c is self.m.turn,
                      out=c not in self.m.game.active_players,
                      wandering=False, bottom=c is self.me,
                      clock="1:00", running=False) for c in SEATS]
        return dict(
            etat="jouable" if not self.m.over else "fini",
            tour="joueur" if self.m.turn is self.me and not self.m.over else "autre",
            seats=seats, pieces=pieces,
            feed="\n".join(["", "1"] + self.moves + ["Take back the move"]),
            url="fake")

    def selected(self):
        return None if self.sel is None else list(
            ms.xy_to_cell(*ms.square_to_xy(self.sel), self.rotation))

    def targets(self):
        return [list(t) for t in self._targets()]

    def click(self, ligne, colonne):
        square = ms.cell_to_square(ligne, colonne, self.rotation)
        piece = self.m.game.board.piece_at(square)
        cell = (ligne, colonne)

        if self.sel is not None and cell in self._targets():
            if self.refuse:
                return True
            move = [m for m in self.m.legal_moves()
                    if m.from_square == self.sel and m.to_square == square][0]
            self.moves.append(move.from_square + move.to_square)
            self.m.play(move)
            self.sel = None
        elif piece is not None and piece.color is self.me \
                and self.m.turn is self.me:
            self.sel = square
        else:
            self.sel = None

        return True


def run(me, plies, spec="placement:1", seed=0, **kw):
    site = FakeSite(me, seed=seed, **kw)
    player = make_factory(spec)(SEATS.index(me))
    game = LiveGame(site, player, sleep=lambda s: None, log=lambda *_: None,
                    max_moves=plies)
    return site, game, game.run()


@pytest.mark.parametrize("me", SEATS)
def test_plays_legal_moves_from_every_seat(me):
    site, game, why = run(me, 4)
    assert why == "move limit"
    assert game.me == me.name.lower()
    assert game.rotation == SEATS.index(me)
    assert game.mine == 4
    assert len(site.moves) >= 4 * 4 - 4          # a full lap each time


def test_a_site_that_refuses_the_move_stops_us():
    # the fake site never plays the click; our wait for the feed times out
    # but the position stays in step, and we try again: bounded by max_moves
    site, game, why = run(Color.RED, 2, refuse=True)
    assert why == "move limit"


def test_a_target_the_site_does_not_show_is_reported():
    site = FakeSite(Color.RED)
    player = make_factory("placement:1")(0)
    game = LiveGame(site, player, sleep=lambda s: None, log=lambda *_: None,
                    max_moves=1)
    site.targets = lambda: []

    with pytest.raises(Desync):
        game.run()


def test_castle_is_clicked_as_the_king_moving_two_squares():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    from blunder_suite import position

    text = open(os.path.join(os.path.dirname(__file__), "data",
                             "melee_blue_3.txt")).read()
    match = position(text, 98)                       # Yellow can castle g14-e14
    site = FakeSite(match.turn)
    site.m = match
    game = LiveGame(site, None, sleep=lambda s: None, log=lambda *_: None)
    game.rotation = site.rotation
    castle = [m for m in match.legal_moves() if m.is_castle][0]
    before = len(match.notation)
    game.click_move(castle)
    assert len(match.notation) == before + 1          # the site played it
    king = match.game.board.piece_at(castle.to_square)
    assert king is not None and king.type.name == "KING"


def test_a_real_site_game_with_a_flagged_seat_is_followed():
    """The move list and pieces of a trial game on the live site (Red flagged
    on its second move, its king walked, 132 entries): every entry must be
    taken, and the position must agree with the page."""
    import json
    import os

    here = os.path.dirname(__file__)
    data = json.load(open(os.path.join(here, "data",
                                       "melee_site_trial_state.json")))
    seats = [dict(camp=c, trait=False, out=c == "red", wandering=False,
                  bottom=c == "red", clock="1:00", running=False)
             for c in ("red", "blue", "yellow", "green")]
    state = dict(etat="jouable", tour="fin", seats=seats, pieces=data["pieces"],
                 moves=data["moves"], feed="", url="x")

    class Page:
        def state(self):
            return state

    log = []
    game = LiveGame(Page(), None, sleep=lambda s: None, log=log.append)
    # (our rules also end this game, by repetition, at the last entry)
    assert game.run() in ("we are out", "game over")
    assert game.fed == len(data["moves"])
    assert game.rotation == 0
    assert Color.RED not in game.match.game.active_players


def test_the_opening_phase_is_waited_out():
    site = FakeSite(Color.RED)
    real = site.state
    calls = {"n": 0}

    def state():
        calls["n"] += 1
        data = real()

        if calls["n"] <= 3:
            data["etat"] = "ouverture"
            data["tour"] = "ouverture"

        return data

    site.state = state
    player = make_factory("placement:1")(0)
    game = LiveGame(site, player, sleep=lambda s: None, log=lambda *_: None,
                    max_moves=1)
    assert game.run() == "move limit"


def test_the_engine_is_never_offered_a_win_claim():
    site = FakeSite(Color.RED)
    game = LiveGame(site, None, sleep=lambda s: None, log=lambda *_: None)
    assert game.match.worth_claiming(Color.RED) is False
    assert game.match.can_claim_win(Color.RED) is False


def test_crit_token_parses():
    assert make_factory("placement:auto:crit")(0).crit is True
    assert make_factory("placement:auto")(0).crit is False


def test_after_we_are_out_it_watches_until_the_page_says_game_over():
    calls = []

    class Page:
        def state(self):
            calls.append(1)
            return dict(etat="jouable", tour="fin", seats=[], pieces=[],
                        moves=[], feed="", url="x", over=len(calls) > 25)

    log = []
    game = LiveGame(Page(), None, sleep=lambda s: None, log=log.append)
    game._watch_to_the_end()
    assert len(calls) == 26                     # stopped when the page said so
    assert "the game is over" in log


def test_watching_gives_up_when_nothing_moves():
    calls = []

    class Page:
        def state(self):
            calls.append(1)
            return dict(etat="jouable", tour="fin", seats=[], pieces=[],
                        moves=[], feed="", url="x", over=False)

    game = LiveGame(Page(), None, sleep=lambda s: None, log=lambda *_: None,
                    watch_stall=3.0)
    game._watch_to_the_end()
    assert len(calls) == 20                     # 3 s at 0.15 s a poll
