"""
Play a game on chess-melee.com: read the position from the page, ask the
engine, click the squares.

`LiveGame` talks to a "page" object with four methods (the real one wraps
Playwright in tools/melee_live.py; tests use a simulated site):

    state()           -> dict as built by melee_site.PAGE_JS (`window.__fs.state()`)
    click(ligne, col) -> click that square of the board
    selected()        -> [ligne, colonne] of the selected piece, or None
    targets()         -> [[ligne, colonne], ...] the site shows as legal

The site's move feed is the single truth about the position: our Match is
only ever advanced by it, never by the move we click, so a mis-click or a
move the site refused cannot put us out of step.
"""

import time

from foursight import melee_site as ms
from foursight.arena import ClockInfo
from foursight.match import Match
from foursight.pieces import Color

SAFETY = 0.5            # seconds taken off our clock for the clicks


class Desync(RuntimeError):
    """The page and our position disagree; moving would be a guess."""


class LiveGame:
    def __init__(self, page, player, *, sleep=time.sleep, poll=0.15,
                 step=None, log=print, max_moves=None, increment=None,
                 watch=True, watch_stall=120.0):
        self.page = page
        self.player = player
        self.sleep = sleep
        self.poll = poll
        self.step = step            # callable(text) that may wait for the user
        self.log = log
        self.max_moves = max_moves
        self.increment = increment  # seconds per move; None: read from play
        self.match = Match(walking_king_random=False)
        # The site has no way to claim a win, and the engine asks to claim
        # before it looks at any move (at 51 points against 30 on move 29 of
        # the first no-clock game): switch the offer off for this game.
        self.match.worth_claiming = lambda *a, **k: False
        self.match.can_claim_win = lambda *a, **k: False
        self.fed = 0
        self.rotation = None
        self.me = None
        self.mine = 0               # moves we clicked
        self.warned = set()
        # after we are out the others play on and the place is only known at
        # the end: keep following until the page says the game is over (or
        # nothing has moved for watch_stall seconds)
        self.watch = watch
        self.watch_stall = watch_stall

    # ---- reading the page -------------------------------------------------
    def _sync(self, state):
        events = ms.parse_events(state)

        if len(events) < self.fed:
            raise Desync("the site's move list got shorter")

        while self.fed < len(events):
            camp, event = events[self.fed]
            self._apply(camp, event)
            self.fed += 1

    def _apply(self, camp, event):
        match = self.match
        color = ms.camp_color(camp) if camp else None

        if match.over:
            raise Desync(f"the game is over here but the site shows {event}")

        if event == "out":
            if color is None:
                raise Desync("the site says a seat is out but not which")

            if color in match.game.active_players:
                match.resign(color, "flag" if color is match.turn else "resign")

            return

        start, end = event
        walker = color is not None and (
            color in match.walking or color not in match.game.active_players)

        if walker:
            # A king walking on after its player left. Where the site and our
            # rules differ about where it may go, we take any legal step: it
            # only matters when a live piece's path crosses that square, and
            # then the next move that does not fit reports it.
            if match.turn is not color:
                return                      # our side already walked it

            legal = [m for m in match.legal_moves()
                     if m.from_square == start and m.to_square == end]
            match.play(legal[0] if legal else match.legal_moves()[0])
            return

        # a walking king that the site no longer lists (it was taken there,
        # but not here, because ours walked elsewhere): let it take its turn
        while (color is not None and match.turn is not color and not match.over
               and match.turn in match.walking):
            match.play(match.legal_moves()[0])

        if color is not None and match.turn is not color:
            raise Desync(
                f"the site has {camp} moving {start}{end} but it is "
                f"{match.turn.name.title()}'s turn here")

        legal = [m for m in match.legal_moves()
                 if m.from_square == start and m.to_square == end]

        if not legal:
            raise Desync(
                f"site move {self.fed + 1} ({match.turn.name.title()} "
                f"{start}{end}) is not legal in our position")

        match.play(legal[0])

    def _pieces(self, state):
        return [(p["camp"], p["ligne"], p["colonne"])
                for p in state["pieces"] if p["alive"]]

    def _check_position(self, state):
        only_ours, only_site = ms.layout_diff(
            self.match, self._pieces(state), self.rotation)
        out = {s["camp"] for s in state["seats"] if s["out"]}
        bad = [(camp, sq) for camp, sq in only_ours | only_site
               if camp not in out]

        if bad:
            raise Desync(f"the board differs from the site at {sorted(bad)}")

        key = (frozenset(only_ours), frozenset(only_site))

        if (only_ours or only_site) and key not in self.warned:
            self.warned.add(key)
            self.log(f"note: the page and our board differ only for eliminated "
                     f"seats: {sorted(only_ours | only_site)}")

    def _clock_info(self, state):
        remaining = {}

        for seat in state["seats"]:
            seconds = ms.parse_clock(seat["clock"])

            if seconds is not None:
                remaining[ms.camp_color(seat["camp"])] = seconds

        if not remaining:
            return ClockInfo({}, 0.0)

        mine = ms.camp_color(self.me)

        if mine in remaining:
            remaining[mine] = max(0.2, remaining[mine] - SAFETY)

        return ClockInfo(remaining,
                         7.0 if self.increment is None else self.increment)

    # ---- clicking ---------------------------------------------------------
    def _cell(self, square):
        return ms.xy_to_cell(*ms.square_to_xy(square), self.rotation)

    def _wait_for(self, test, seconds):
        end = time.perf_counter() + seconds

        while time.perf_counter() < end:
            if test():
                return True

            self.sleep(0.05)

        return test()

    def click_move(self, move):
        start = self._cell(move.from_square)
        end = self._cell(move.to_square)

        self.page.click(*start)

        if not self._wait_for(
                lambda: end in [tuple(t) for t in self.page.targets()], 2.0):
            shown = sorted(ms.cell_to_square(l, c, self.rotation)
                           for l, c in self.page.targets())
            raise Desync(
                f"the site does not offer {move.from_square}{move.to_square} "
                f"(it shows {shown or 'nothing selected'})")

        self.page.click(*end)

    def _watch_to_the_end(self):
        """We are out: follow the other three until the game is over, so the
        saved game and the final places are complete."""
        self.log("watching the rest of the game")
        stalled = 0
        limit = max(1, int(self.watch_stall / self.poll))
        last = self.fed

        while stalled < limit:
            state = self.page.state()

            try:
                self._sync(state)
            except Desync as error:
                self.log(f"stopped following: {error}")
                return

            if (state.get("over") or self.match.over
                    or state.get("etat") not in (None, "jouable")):
                self.log("the game is over")
                return

            if self.fed != last:
                last = self.fed
                stalled = 0
            else:
                stalled += 1

            self.sleep(self.poll)

        self.log("nothing moved for a while: no longer watching")

    # ---- the loop ---------------------------------------------------------
    def run(self):
        """Play until the game is over (or max_moves of ours). Returns the
        reason it stopped."""
        idle = 0
        ended = 0

        while True:
            state = self.page.state()

            etat = state.get("etat")

            if etat == "ouverture":
                # the opening of a new game (seen right after Play): wait
                self.sleep(self.poll)
                continue

            if etat not in (None, "jouable"):
                ended += 1

                if ended >= 5:
                    self.log(f"game state is now {etat!r}")
                    return "game over"

                self.sleep(self.poll)
                continue

            ended = 0

            self._sync(state)

            if self.rotation is None:
                self.rotation = ms.find_rotation(self.match, self._pieces(state))
                bottom = [s["camp"] for s in state["seats"] if s["bottom"]]

                if len(bottom) != 1:
                    raise Desync("cannot tell which seat is ours")

                self.me = bottom[0]
                self.log(f"we are {self.me}, board turned {self.rotation} "
                         "quarter(s)")

            if self.match.over:
                self.log("the game is over")
                return "game over"

            mine = [x for x in state["seats"] if x["camp"] == self.me][0]

            if mine["out"] or state.get("tour") == "fin":
                self.log("we are out of the game")

                if self.watch:
                    self._watch_to_the_end()

                return "we are out"

            ours = state.get("tour") == "joueur"
            expected = self.match.turn.name.lower() == self.me

            if not ours:
                idle += 1
                self.sleep(self.poll)
                continue

            if not expected:
                # the page says it is our turn but our position says not: it
                # may just be the feed catching up
                idle += 1

                if idle > 40:
                    raise Desync("the site says it is our move, we think it "
                                 f"is {self.match.turn.name}'s")

                self.sleep(self.poll)
                continue

            idle = 0
            self._check_position(state)

            if self.max_moves is not None and self.mine >= self.max_moves:
                return "move limit"

            info = self._clock_info(state)
            began = time.perf_counter()
            decision = self.player.choose(self.match, info)
            action = decision.action

            if isinstance(action, str):
                self.log(f"the engine wants to {action!r}, which the site "
                         "cannot do: stopping (use the noclaim token)")
                return "engine asked for " + action

            spent = time.perf_counter() - began
            search = getattr(self.player, "last_search", None) or {}
            self.log(f"{self.me.title()}: {action.from_square}-{action.to_square}"
                     f"  (depth {search.get('depth', '?')}, {spent:.1f}s, "
                     f"clock {info.remaining.get(ms.camp_color(self.me), 0):.0f}s)")

            if self.step is not None:
                self.step(f"click {action.from_square}{action.to_square}? ")

            self.click_move(action)
            self.mine += 1

            # wait for the site to take it
            before = self.fed
            self._wait_for(
                lambda: len(ms.parse_events(self.page.state())) > before,
                4.0)
