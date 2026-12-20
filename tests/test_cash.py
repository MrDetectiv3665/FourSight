import os

from foursight.botspecs import make_factory
from foursight.replay import entries, parse_move
from foursight.match import Match

PATH = os.path.join(os.path.dirname(__file__), "data", "arena24_game.pgn")


def position(ply):
    text = "\n".join(l for l in open(PATH).read().splitlines()
                     if l[:1].isdigit())
    match = Match(walking_king_random=False)

    for entry in entries(text)[:ply - 1]:
        who = match.turn

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        match.play(parse_move(match, entry))

    return match


def scores(spec, depth):
    match = position(176)       # Green may take Red's bishop on i1 with the j2 pawn
    bot = make_factory(spec)(1)
    bot._prepare(match)
    moves = sorted(match.legal_moves(),
                   key=lambda m: (m.from_square, m.to_square))
    values = bot._root_scores(match.game, moves, depth)
    values = list(values.values()) if isinstance(values, dict) else list(values)

    return moves, values


def test_cash_token_parses():
    assert make_factory("placement:auto")(1).cash == 0
    assert make_factory("placement:auto:cash")(1).cash == 0.2
    assert make_factory("placement:auto:cash0.3")(1).cash == 0.3


def test_cash_lifts_a_sure_free_capture_to_the_top_but_not_past_it():
    moves, plain = scores("placement:auto:mt1", 2)
    _, lifted = scores("placement:auto:mt1:cash", 2)
    take = next(i for i, m in enumerate(moves)
                if (m.from_square, m.to_square) == ("j2", "i1"))

    assert plain[take] < max(plain) - 0.05          # the search ranks it below
    assert max(lifted) - max(plain) < 1e-5          # nothing is lifted past the best
    assert lifted[take] == max(lifted)
    assert sum(1 for a, b in zip(plain, lifted) if a != b) == 1


def test_endgame_ab_starts_from_the_real_points_of_the_game():
    """The Game's own points lack the checkmate bonus, the Match has it."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import endgame_ab

    match = position(330)       # Green mated at entry 81: +20 in the Match only

    assert any(match.points[c] != match.game.points.get(c, 0)
               for c in match.points)
    source = open(endgame_ab.__file__).read()
    assert "start = dict(match0.points)" in source


def test_recheck_looks_at_a_capture_first_among_tied_moves():
    """Arena 24 game 1, entry 188: the j2 pawn can take Red's bishop, the
    last depth scores it a little below dozens of tied quiet moves, and the
    partial pass must still reach it."""
    from foursight.arena import ClockInfo, SearchPlayer
    from foursight.pieces import Color

    match = position(188)
    bot = make_factory("placement:auto:recheck:nonative")(1)
    seen = []
    real = SearchPlayer._root_scores

    def spy(self, game, moves, depth):
        if depth == 4:
            seen.append((moves[0].from_square, moves[0].to_square))

        return real(self, game, moves, depth)

    SearchPlayer._root_scores = spy

    try:
        bot.choose(match, ClockInfo({c: 100.0 for c in Color}, 7.0))
    finally:
        SearchPlayer._root_scores = real

    assert ("j2", "i1") in seen[:6]
