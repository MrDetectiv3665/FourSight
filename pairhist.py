"""Pair history for the opponent model (spec token `oppmpair`).

Strong players' capture decisions depend on what the same two players did
earlier in the game: each (mover, target) pair keeps a decayed residual
h = decay * h + took - rate over the mover's decisions in which a capture of a
live piece of `target` was available (`took`: one was captured; `rate`: how
often a capture of that seat's piece is taken when available, a plain share
from the corpus, see tools/alliance_free.py). oppmodel.apply_seat adds
mine * h[(mover, target)] + theirs * h[(target, mover)] to the log-odds of
such a capture, with coefficients fitted in data/opp_seat.json ("pair").

PairHistory follows the live game on a shadow Match fed from the record
(match.notation), so the position each earlier move was chosen in is known;
update(match) returns the dict {(mover colour name, target colour name): h}
for the search's root, fixed during the search.
"""

from foursight.match import Match, move_key
from foursight import replay as R

SEATS = ["RED", "BLUE", "YELLOW", "GREEN"]


class PairHistory:
    def __init__(self, cfg):
        self.decay = cfg["decay"]
        self.rates = {int(k): v for k, v in cfg["rates"].items()}
        self._reset()

    def _reset(self):
        self.shadow = Match(walking_king_random=False)
        self.tokens = []
        self.h = {}

    def _before(self, number, entry, match):
        who = match.turn

        if who in match.walking:
            return

        legal = list(match.legal_moves())
        chosen = R.parse_move(match, entry)
        key = move_key(chosen)
        me = SEATS.index(who.name)
        have = set()
        took = set()

        for m in legal:
            c = m.captured_piece

            if c is None or c.zombie or c.color is who:
                continue

            k = (SEATS.index(c.color.name) - me) % 4
            have.add(k)

            if move_key(m) == key:
                took.add(k)

        for k in have:
            tgt = SEATS[(me + k) % 4]
            old = self.h.get((who.name, tgt), 0.0)
            self.h[(who.name, tgt)] = (self.decay * old
                                       + (1.0 if k in took else 0.0) - self.rates.get(k, 0.1))

    def update(self, live):
        tokens = [text for _color, text in live.notation if not text.startswith("#")]
        n = len(self.tokens)

        if len(tokens) < n or tokens[:n] != self.tokens:
            self._reset()
            n = 0

        if len(tokens) > n:
            R.replay("", match=self.shadow, before_entry=self._before, entry_list=tokens[n:])
            self.tokens = tokens

        return dict(self.h)