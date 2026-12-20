"""
Tests for time management: move_budget, iterative deepening and aborting
a search that runs out of time.

Run from the project root:  python -m pytest tests/test_timed_search.py -v
"""

from foursight.arena import time_factor
from foursight.arena import ClockInfo, SearchPlayer, move_budget, play_game
from foursight.arena import RandomPlayer
from foursight.clock import TimeControl
from foursight.match import Match, move_key
from foursight.pieces import Color
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


def fingerprint(match):
    game = match.game
    pieces = sorted(
        (p.id, p.square, p.type.name, p.has_moved, p.state.name)
        for p in game.board.pieces()
    )

    return (
        game.board.hash, compute_hash(game), game.turn, len(game.history),
        dict(game.points), pieces,
    )


def timed(seconds, **kw):
    kw.setdefault("evaluator", "placement")
    kw.setdefault("qdepth", 2)

    return SearchPlayer(timed=True, movetime=seconds, **kw)


# ---------------------------------------------------------------
# move_budget
# ---------------------------------------------------------------

def test_budget_is_a_share_of_the_clock_plus_the_increment():
    # 1|7 at the start: 60 s over 35 moves + 90% of 7 s
    assert abs(move_budget(60, 7, 0) - (60 / 35 + 6.3)) < 1e-9


def test_budget_never_exceeds_forty_percent_of_the_clock():
    assert move_budget(10, 7, 0) <= 4.0 + 1e-9


def test_budget_keeps_a_reserve_and_is_never_negative():
    assert move_budget(0, 0, 0) == 0.0
    assert move_budget(1.0, 7, 50) <= 0.9 + 1e-9
    assert move_budget(0.05, 0, 50) >= 0.0


def test_budget_grows_as_the_expected_game_shortens():
    assert move_budget(60, 0, 30) > move_budget(60, 0, 0)


# ---------------------------------------------------------------
# the timed player
# ---------------------------------------------------------------

def test_timed_player_returns_a_legal_move_and_reports_its_depth():
    match = Match()
    player = timed(0.3)

    move = player.choose(match, None).action

    assert move_key(move) in {move_key(m) for m in match.legal_moves()}
    assert player.last_search["depth"] >= 1


def test_more_time_reaches_at_least_as_deep():
    shallow, deep = timed(0.02), timed(1.5)

    shallow.choose(Match(), None)
    deep.choose(Match(), None)

    assert deep.last_search["depth"] >= shallow.last_search["depth"]
    assert deep.last_search["depth"] >= 2


def test_stays_within_the_time_given():
    player = timed(0.3)

    player.choose(Match(), None)

    assert player.last_search["seconds"] < 0.3 + 0.35   # one check interval


def test_the_board_is_restored_when_the_search_is_cut_off():
    match = Match()
    before = fingerprint(match)
    player = timed(0.0, qdepth=3)

    decision = player.choose(match, None)

    assert player.last_search["depth"] == 0          # nothing finished
    assert fingerprint(match) == before
    assert move_key(decision.action) in {move_key(m) for m in match.legal_moves()}


def test_the_board_is_restored_after_a_finished_search_too():
    match = Match()
    before = fingerprint(match)

    timed(0.2).choose(match, None)

    assert fingerprint(match) == before


def test_a_cut_off_search_can_be_followed_by_another():
    match = Match()
    player = timed(0.0, qdepth=3)
    player.choose(match, None)

    player.movetime = 0.3
    move = player.choose(match, None).action

    assert player.last_search["depth"] >= 1
    assert move_key(move) in {move_key(m) for m in match.legal_moves()}


def test_clock_info_sets_the_budget():
    match = Match()
    player = timed(99.0)             # movetime must be ignored with a clock
    info = ClockInfo({R: 3.0, B: 3.0, Y: 3.0, G: 3.0}, 0.0)

    player.choose(match, info)

    # (the quiet opening gets 0.6 of the usual budget: see time_factor)
    expected = move_budget(3.0, 0.0, 0) * time_factor(
        match.game, match.legal_moves(), match.ply
    )

    assert abs(player.last_search["budget"] - expected) < 1e-9


def test_a_single_legal_move_is_played_at_once():
    match = Match()
    player = timed(5.0)
    only = match.legal_moves()[0]
    match.legal_moves = lambda: [only]

    started = player.timer()
    move = player.choose(match, None).action

    assert move is only
    assert player.timer() - started < 1.0


def test_timed_players_finish_a_game_on_a_short_clock():
    players = {
        R: timed(0.0, evaluator="classic", qdepth=0),
        B: RandomPlayer(1), Y: RandomPlayer(2), G: RandomPlayer(3),
    }
    outcome = play_game(players, TimeControl.parse("15 sec"), max_plies=24)

    assert outcome.result is not None
    assert outcome.match.eliminated.get(R) != "flag"


def test_the_timed_player_plays_the_best_move_it_found():
    from foursight.pieces import PieceType as P
    from tests.test_quiescence import match_from

    match = match_from([
        (R, P.KING, "e2"), (R, P.ROOK, "d5"),
        (B, P.KING, "a8"), (B, P.QUEEN, "g5"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    for seed in range(3):
        move = timed(0.3, seed=seed).choose(match, None).action

        assert (move.from_square, move.to_square) == ("d5", "g5")


def test_longer_assumed_game_spends_the_clock_more_slowly():
    from foursight.botspecs import make_factory

    # default: 30s over 35 moves; len60: over 60 moves (floor 24)
    assert abs(move_budget(30, 0, 0) - 30 / 35) < 1e-9
    assert abs(move_budget(30, 0, 0, 60, 24) - 30 / 60) < 1e-9
    # late in a long game the default has hit its floor of 10 moves left
    assert move_budget(5, 0, 40) == 0.5
    assert move_budget(5, 0, 40, 60, 24) < 0.25

    bot = make_factory("placement:auto:len60")(1)
    assert bot.game_length == 60
    assert make_factory("placement:auto:len35")(1).game_length == 35


def test_recheck_looks_at_the_best_moves_one_ply_deeper_when_time_is_short():
    from foursight.arena import SearchPlayer
    from foursight.botspecs import make_factory
    assert make_factory("placement:auto:recheck")(1).partial is True
    assert make_factory("placement:auto")(1).partial is False

    match = Match()
    bot = make_factory("placement:auto:recheck")(1)
    bot._prepare(match)
    moves = sorted(match.legal_moves(), key=str)
    prev = {id(m): 0.0 for m in moves}
    prev[id(moves[0])] = float("-inf")           # ruled out stays out
    found = bot._partial_pass(match.game, moves, prev, 2, 30.0,
                              len(match.game.history))

    assert found and all(m is not moves[0] for m, _ in found)
    assert len(found) == len(moves) - 1          # plenty of time: all of them

    # a search that is cut off in the middle of a line: whatever finished is
    # kept, and the board is put back as it was
    from foursight.search import SearchTimeout

    game = match.game
    calls = []

    def cut_off(g, ms, depth):
        calls.append(ms[0])

        if len(calls) == 3:
            g.make_move(ms[0])              # left mid-line, as a timeout does
            raise SearchTimeout

        return [1.0]

    bot._root_scores = cut_off
    before = len(game.history)
    partial = bot._partial_pass(game, moves, prev, 2, 30.0, before)

    assert len(partial) == 2 and len(game.history) == before


def test_an_interrupted_search_leaves_no_trace_in_the_game():
    """A search stopped by the clock must leave the turn, the hash and the
    'escaped' set as they were (a piece left in `escaped` would be taken to
    be untakeable in every later search of the game)."""
    import os
    import sys

    import foursight.search as search_module
    from foursight.replay import entries
    from foursight.search import SearchTimeout
    from foursight.zobrist import compute_hash

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "tools"))
    import explain
    import tactic_suite as ts

    path = os.path.join(root, "data", "games", "game_100735624.txt")
    text = open(path, encoding="utf-8").read()
    ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
    real = search_module.check_deadline
    left = [None]

    def cut(game):
        if left[0] is not None:
            left[0] -= 1

            if left[0] <= 0:
                left[0] = None
                raise SearchTimeout

        return real(game)

    search_module.check_deadline = cut

    try:
        for ply in (60, 100):
            match = ts.prefix(ents, ply)
            game = match.game

            if match.turn not in game.active_players:
                continue

            bot = explain.make(2, True)
            bot._prepare(match)
            moves = sorted(match.legal_moves(), key=lambda x: tuple(ts.key_of(x)))
            turn, size = game.turn, len(game.history)

            for cutoff in (40, 101, 223, 284, 467, 589):  # leaked before the fix
                left[0] = cutoff

                try:
                    bot._root_scores(game, moves, 2)
                except SearchTimeout:
                    while len(game.history) > size:
                        game.undo_move()

                left[0] = None
                assert game.turn is turn
                assert not game.escaped
                assert game.board.hash == compute_hash(game)
    finally:
        search_module.check_deadline = real


def test_bud_token_scales_the_budget_within_the_usual_limits():
    from foursight.botspecs import make_factory
    from foursight.arena import ClockInfo
    from foursight.match import Match

    match = Match()
    info = ClockInfo({c: 30.0 for c in Color}, 0.0)
    base = make_factory("placement:auto:bud1")(1)
    more = make_factory("placement:auto:bud1.5")(1)

    assert more.budget_scale == 1.5 and base.budget_scale == 1.0
    assert abs(more._budget(match, info) - 1.5 * base._budget(match, info)) < 1e-9

    info = ClockInfo({c: 2.0 for c in Color}, 0.0)      # nearly out: capped
    assert more._budget(match, info) <= 0.4 * 2.0 + 1e-9


def test_rcap_caps_the_growth_guessed_for_the_next_depth():
    """Depth 2 took 100 times as long as depth 1, so the next depth was
    guessed to need 100 seconds and the search stopped with most of the
    budget unused. rcap10 guesses at most 10 times, and the real next depth
    (5 s) fits."""
    from foursight.botspecs import make_factory
    from foursight.arena import ClockInfo
    from foursight.match import Match

    def run(spec):
        now = [0.0]
        bot = make_factory(spec)(1)
        bot.timer = lambda: now[0]
        cost = {1: 0.01, 2: 1.0, 3: 5.0, 4: 40.0}

        def fake(game, moves, depth):
            now[0] += cost[depth]
            return [0.0] * len(moves)

        bot._root_scores = fake
        bot.choose(Match(), ClockInfo({c: 300.0 for c in Color}, 7.0))
        return bot.last_search

    plain = run("placement:auto")
    capped = run("placement:auto:rcap10")
    assert plain["depth"] == 2 and plain["stop"] == "P"
    assert plain["predicted"] > 90
    assert capped["depth"] == 3 and capped["stop"] == "P"
