"""
The newer personalities (foursight/personalities_more.py) and the hidden
traits (foursight/traits.py).

Run from the project root:  python -m pytest tests/test_new_personalities.py -v
"""

import pytest

from foursight import traits
from foursight.arena import RandomPlayer, play_game
from foursight.botspecs import make_factory
from foursight.personalities import (
    LONG_NAMES, REGISTRY, Context, analyze_full, prof,
)
from foursight.pieces import Color, PieceType
from tests.test_quiescence import match_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType

NEW = ["usurper", "opener", "ambush", "optop", "rpred", "comeback",
       "parasite", "escalator", "deesc", "crown", "converter"]


def clockless():
    return 0.0


@pytest.mark.parametrize("name", NEW)
def test_new_bots_play_legal_games(name):
    players = {R: REGISTRY[name](1), B: RandomPlayer(2),
               Y: REGISTRY[name](3), G: RandomPlayer(4)}
    outcome = play_game(players, None, max_plies=60, clock=clockless)

    assert outcome.result is not None


def test_long_names_point_at_registered_bots():
    for long in ("usurper", "opener", "ambusher", "opportunistic opportunist",
                 "reverse predator", "comeback kid", "parasitic",
                 "escalator", "de-escalator"):
        assert LONG_NAMES[long] in REGISTRY


def test_opening_a_lane_is_measured():
    # The e2 pawn blocks the rook on e1's file; pushing it opens the file.
    match = match_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e1"), (R, P.PAWN, "e2"),
        (B, P.KING, "a8"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    ctx = Context(match)
    by_move = {
        (m.from_square, m.to_square):
            analyze_full(match, m, {"lanes"}, ctx).opens
        for m in match.legal_moves()
    }

    assert by_move[("e2", "e3")] > 0
    assert by_move[("g1", "f1")] == 0


def test_traits_parse():
    assert traits.parse("vengeful+greedy") == ("vengeful", "greedy")
    assert len(traits.parse("?")) == 2
    assert len(traits.parse("?3")) == 3
    assert traits.parse("?", 5) == traits.parse("?", 5)

    with pytest.raises(ValueError):
        traits.parse("fluffy")


def test_spec_with_traits_sets_them_and_a_bad_one_fails():
    bot = make_factory("gambler/vengeful+greedy")(1)

    assert bot.name == "gambler"
    assert bot.traits == ("vengeful", "greedy")
    assert make_factory("gambler")(1).traits == ()

    with pytest.raises(ValueError):
        make_factory("gambler/nonsense")


def test_greedy_raises_the_capture_weight_and_fearful_the_king_fear():
    base = prof({"capture": 1.0})
    match = match_from([
        (R, P.KING, "g1"), (B, P.KING, "a8"), (Y, P.KING, "j14"),
        (G, P.KING, "n10"),
    ])
    ctx = Context(match)
    bot = make_factory("gambler/greedy+fearful")(1)

    shaped = traits.shape(bot, ctx, base)

    assert shaped.w["capture"] > 1.0
    assert shaped.w["king_exposure"] < 0
    assert base.w == {"capture": 1.0}           # the original is untouched


def test_jealous_marks_the_richest_opponent_and_loyal_a_helper():
    match = match_from([
        (R, P.KING, "g1"), (B, P.KING, "a8"), (B, P.QUEEN, "a9"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    ctx = Context(match)
    bot = make_factory("gambler/jealous")(1)
    traits.add_roles(bot, ctx)

    assert "rich" in ctx.roles[B]
    assert "rich" not in ctx.roles[Y]


def test_traited_bots_still_play_a_game():
    players = {
        R: make_factory("gambler/?3")(1), B: make_factory("hermit/?")(2),
        Y: make_factory("killer/opportunistic+loyal")(3),
        G: make_factory("ally/jealous+vengeful")(4),
    }
    outcome = play_game(players, None, max_plies=80, clock=clockless)

    assert outcome.result is not None


def test_all_seatings_has_24_distinct_balanced_orders():
    from foursight.arena import all_seatings

    seatings = all_seatings(["a", "b", "c", "d"])
    orders = {tuple(s.values()) for s in seatings}

    assert len(seatings) == len(orders) == 24

    for start in range(0, 24, 4):           # a group: every bot in every seat
        group = seatings[start:start + 4]

        for color in group[0]:
            assert {s[color] for s in group} == {"a", "b", "c", "d"}


def test_a_bot_with_traits_shows_them_in_its_name():
    from foursight.arena import display_name

    bot = make_factory("gambler/vengeful+greedy")(1)

    assert display_name(bot) == "gambler[vengeful+greedy]"
    assert display_name(make_factory("gambler")(1)) == "gambler"


def test_hanging_pieces_lower_strength_only_when_two_hang():
    from foursight.placement import PlacementParams, strengths_of

    one = match_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e4"),
        (B, P.KING, "a8"), (B, P.KNIGHT, "f6"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    two = match_from([
        (R, P.KING, "g1"), (R, P.ROOK, "e4"), (R, P.BISHOP, "g4"),
        (B, P.KING, "a8"), (B, P.KNIGHT, "f6"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    plain, careful = PlacementParams(), PlacementParams(hanging_weight=0.5)

    def strength(match, params):
        game = match.game
        game.capture_points = dict(match.rules.capture_points)
        game.points = dict(match.points)

        return strengths_of(game, params)[R]

    # one loose rook is assumed to be saved on its turn: no change
    assert strength(one, careful) == strength(one, plain)
    # two loose pieces: the lesser one is lost
    assert strength(two, careful) < strength(two, plain)


def test_spec_flags_ev2_and_time2():
    player = make_factory("placement:auto:ev2:time2")(1)

    assert player.params.hanging_weight > 0
    assert player.think_hard
    assert make_factory("placement:auto")(1).params.hanging_weight == 0.0


def test_king_safety_from_shared_spots_matches_a_fresh_scan():
    from foursight.placement import PlacementParams, _king_safety
    from foursight.replay import replay

    match = replay(
        "1. Ne1-f3 .. b9-d9 .. Ne14-f12 .. Nn10-l11\n"
        "2. e2-e4 .. Qa8xf13+ .. Kg14xQf13 .. Nn5-l4"
    )
    board = match.game.board
    params = PlacementParams(king_cover_weight=0.3, king_pressure_weight=0.4)
    playing = list(match.game.active_players)
    spots = [
        (p.color, p.type, *board._name_to_coords(p.square))
        for p in board._pieces.values() if not p.zombie
    ]

    for color in playing:
        assert _king_safety(board, color, playing, params, spots) == \
            _king_safety(board, color, playing, params)


def test_has_legal_move_agrees_with_listing_the_moves():
    from foursight.replay import replay
    from foursight.rules import generate_all_legal_moves, has_legal_move

    match = replay(
        "1. Ne1-f3 .. b9-d9 .. Ne14-f12 .. Nn10-l11\n"
        "2. e2-e4 .. Qa8xf13+ .. Kg14xQf13 .. Nn5-l4"
    )

    for color in match.game.active_players:
        assert has_legal_move(match.game, color) == bool(
            generate_all_legal_moves(match.game, color)
        )


def test_qfast_captures_are_ordered_best_trade_first():
    from foursight.ordering import order_captures_quick
    from foursight.botspecs import make_factory
    from foursight.replay import replay
    from tools.speed_bench import GAME

    match = replay("\n".join(GAME.strip().split("\n")[:8]))
    game = match.game
    from foursight.rules import generate_all_legal_moves
    captures = [m for m in generate_all_legal_moves(game, game.turn)
                if m.captured_piece is not None]
    scores = order_captures_quick(game, captures)

    if len(captures) >= 2:
        values = [scores[id(m)] for m in captures]
        assert values == sorted(values, reverse=True)

    assert make_factory("placement:2:2:qfast")(1) is not None


def test_cheap_order_puts_best_capture_first_and_flag_parses():
    from foursight.ordering import order_cheap
    from foursight.replay import replay
    from foursight.rules import generate_all_legal_moves
    from tools.speed_bench import GAME

    match = replay("\n".join(GAME.strip().split("\n")[:8]))
    game = match.game
    moves = generate_all_legal_moves(game, game.turn)
    before = len(moves)
    scores = order_cheap(game, moves)
    values = [scores[id(m)] for m in moves]

    assert len(moves) == before
    assert values == sorted(values, reverse=True)
    assert make_factory("placement:auto:mt0.5:qfast:cheap")(1).cheap is True


def test_cheap_order_ranks_a_checking_rook_move_above_quiet_ones():
    from foursight.ordering import _checks_from, order_cheap
    from foursight.rules import generate_all_legal_moves
    from tests.test_quiescence import game_from

    R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
    game = game_from([
        (R, PieceType.KING, "h1"), (B, PieceType.KING, "a8"),
        (Y, PieceType.KING, "g14"), (G, PieceType.KING, "n7"),
        (R, PieceType.ROOK, "c3"),
    ])
    moves = generate_all_legal_moves(game, R)
    rook = [m for m in moves if m.piece.type is PieceType.ROOK]
    board = game.board
    ba = board.king_of(B)
    kings = [(ba.square, *board._name_to_coords(ba.square))]

    check = next(m for m in rook if m.to_square == "c8")
    quiet = next(m for m in rook if m.to_square == "c4")

    assert _checks_from(board, check, kings)
    assert not _checks_from(board, quiet, kings)

    scores = order_cheap(game, moves)

    assert scores[id(check)] > scores[id(quiet)]


def test_time3_flag_parses():
    bot = make_factory("placement:auto:mt0.5:qfast:cheap:time3")(1)

    assert bot.time3 is True and bot.cheap is True


def test_taking_a_king_is_a_checkmate_not_a_capture():
    # A king left capturable (another player's move uncovered it) is
    # taken: that player is checkmated and out, and the taker scores the
    # checkmate points once, not a capture on top.
    from foursight.match import Match
    from foursight.scoring import ScoringRules
    from tests.test_quiescence import game_from

    R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
    game = game_from([
        (R, PieceType.KING, "h1"), (B, PieceType.KING, "a8"),
        (Y, PieceType.KING, "g14"), (G, PieceType.KING, "n6"),
        (G, PieceType.ROOK, "n8"), (R, PieceType.PAWN, "b2"),
    ], turn=G)
    match = Match(game, ScoringRules(
        insufficient_material_draw=False, no_progress_draw_moves=0,
        repetition_draw=0,
    ))
    taken = [m for m in match.legal_moves()
             if m.to_square == "a8" and m.captured_piece is not None]

    assert taken, "the rook should be able to take the king"

    before = match.points[G]
    match.play(taken[0])

    assert B in match.eliminated
    assert match.eliminated[B] == "checkmate"
    assert match.points[G] - before == match.rules.checkmate_points


def test_nb_option_penalises_stepping_straight_back():
    from types import SimpleNamespace

    bot = make_factory("usurper:nb")(1)
    plain = make_factory("usurper")(1)

    assert bot.backtrack_penalty > 0 and plain.backtrack_penalty == 0

    piece = SimpleNamespace(id="p1")
    back = SimpleNamespace(piece=piece, to_square="a4", from_square="a5",
                           captured_piece=None, promotion=None)
    other = SimpleNamespace(piece=piece, to_square="a6", from_square="a5",
                            captured_piece=None, promotion=None)
    match = SimpleNamespace(ply=20)
    bot.came_from["p1"] = ("a4", 18)

    assert bot._is_backtrack(match, back)
    assert not bot._is_backtrack(match, other)

    bot.came_from["p1"] = ("a4", 2)         # long ago: no longer a shuffle
    assert not bot._is_backtrack(match, back)


def test_search_takes_a_king_left_capturable():
    from foursight.arena import SearchPlayer
    from foursight.match import Match
    from foursight.scoring import ScoringRules
    from tests.test_quiescence import game_from

    R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
    game = game_from([
        (R, PieceType.KING, "h1"), (B, PieceType.KING, "a8"),
        (Y, PieceType.KING, "g14"), (G, PieceType.KING, "n6"),
        (G, PieceType.ROOK, "n8"), (R, PieceType.PAWN, "b2"),
        (G, PieceType.PAWN, "m5"), (Y, PieceType.PAWN, "f13"),
    ], turn=G)
    match = Match(game, ScoringRules(
        insufficient_material_draw=False, no_progress_draw_moves=0,
        repetition_draw=0,
    ))

    for depth in (1, 2):
        player = SearchPlayer(depth, 0, evaluator="placement", qdepth=0)
        move = player.choose(match, None).action

        assert (move.from_square, move.to_square) == ("n8", "a8"), depth


def test_stalled_leader_hands_move_to_search():
    from foursight.finish import STALL_TURNS, stall_move
    from foursight.botspecs import make_factory
    from foursight.match import Match
    from foursight.game import Game
    from foursight.scoring import ScoringRules

    match = Match()
    bot = make_factory("hoard")(1)
    moves = [stall_move(bot, match, None) for _ in range(STALL_TURNS + 1)]

    assert all(m is None for m in moves[:STALL_TURNS])
    assert moves[STALL_TURNS] is not None


def test_stall_counter_resets_when_something_happens():
    from foursight.finish import STALL_TURNS, stall_move
    from foursight.match import Match

    match = Match()
    bot = make_factory("hoard")(1)

    for _ in range(STALL_TURNS):
        assert stall_move(bot, match, None) is None

    match.points[match.turn] += 1                  # something happened

    assert stall_move(bot, match, None) is None
    assert bot._stall_turns == 0


def test_timed_bots_default_to_qfast_and_instant():
    bot = make_factory("placement:auto:mt0.5:sched8-6-4-3")(1)
    assert bot.quick_q and bot.instant

    off = make_factory("placement:auto:noqfast:noinstant")(1)
    assert not off.quick_q and not off.instant

    fixed = make_factory("placement:2:2")(1)
    assert not fixed.quick_q and not fixed.instant


def test_instant_fallback_gives_a_move_when_no_time():
    from foursight.arena import ClockInfo
    from foursight.match import Match

    match = Match()
    bot = make_factory("placement:auto")(1)
    decision = bot.choose(match, ClockInfo({match.turn: 0.2}, 0.0))

    assert decision.action in match.legal_moves()
    assert bot.depth_hist.get(0, 0) + bot.depth_hist.get(1, 0) >= 1


def test_timed_bots_default_to_qsee():
    assert make_factory("placement:auto:mt2")(1).qsee
    assert not make_factory("placement:auto:noqsee:mt2")(1).qsee
    assert not make_factory("placement:2")(1).qsee       # fixed depth: off
    assert make_factory("placement:2:qsee")(1).qsee


def test_chkext_and_coop_tokens_are_off_unless_asked():
    plain = make_factory("placement:auto:mt2")(1)
    assert plain.chkext == 0 and plain.coop == 0.0

    on = make_factory("placement:auto:chkext:coop3:mt2")(1)
    assert on.chkext == 2 and on.coop == 0.3


def test_check_extension_searches_through_a_check_at_the_horizon():
    from foursight.replay import replay
    from foursight.search import search
    from foursight.arena import SearchPlayer

    text = open("data/games/game_112593760.txt").read()
    lines = [l for l in text.split("\n") if l[:1].isdigit()]
    nodes = {}

    for ext in (0, 2):
        match = replay("\n".join(lines[:20]))
        bot = SearchPlayer(2, 1, evaluator="placement", qdepth=2,
                           quick_q=True, prune=True, tiered=True, beam=8,
                           qsee=True, chkext=ext)
        bot._prepare(match)
        game = match.game
        bot._root_scores(game, sorted(match.legal_moves(),
                         key=lambda m: (m.from_square, m.to_square,
                                        str(m.promotion))), 2)
        nodes[ext] = game.search_stats.nodes
        assert game.ext_used == 0           # the budget is always given back

    assert nodes[2] >= nodes[0]


def test_qevade_is_the_default_for_timed_placement_and_noqevade_removes_it():
    assert make_factory("placement:auto:mt2")(1).qevade
    assert make_factory("placement:auto:qevade:mt2")(1).qevade
    assert not make_factory("placement:auto:noqevade:mt2")(1).qevade
    # only the timed placement bot has it; fixed-depth specs do not
    assert not make_factory("placement:2")(1).qevade


def test_coopmate_token_builds_a_bot_that_avoids_the_coop_mate():
    from foursight.botspecs import make_factory
    from tests.test_real_positions import (
        _arena_212_before_yellow_round_6, root_values,
    )

    bot = make_factory("placement:auto:coopmate:mt1")(1)
    assert bot.coopmate

    match = _arena_212_before_yellow_round_6()
    bot._prepare(match)
    game = match.game
    moves = match.legal_moves()
    scores = bot._score_root(game, moves, 2)
    by_move = {(m.from_square, m.to_square): s for m, s in zip(moves, scores)}

    assert by_move[("d14", "d13")] == float("-inf")
    assert by_move[("e14", "f12")] > float("-inf")


def test_mat_token_sets_the_material_weight():
    from foursight.botspecs import make_factory

    bot = make_factory("placement:auto:mat0.6:mt1")(1)

    assert bot.params.material_weight == 0.6


def test_temp_token_sets_the_temperature():
    from foursight.botspecs import make_factory

    bot = make_factory("placement:auto:mat1.4:temp17:mt1")(1)

    assert bot.params.temperature == 17.0
    assert bot.params.material_weight == 1.4


def test_saveall_token_applies_the_save_rule_at_every_depth():
    from foursight.botspecs import make_factory

    assert make_factory("placement:auto:save:mt1")(1).SAVE_MAX_DEPTH == 1
    bot = make_factory("placement:auto:saveall:mt1")(1)
    assert bot.savethreat and bot.SAVE_MAX_DEPTH > 1


def test_tm2_token_and_the_bank_stays_within_budget():
    import time
    from foursight.botspecs import make_factory
    from foursight.arena import ClockInfo
    from foursight.match import Match

    bot = make_factory("placement:auto:tm2:mt0.2")(1)
    assert bot.tm2

    match = Match(walking_king_random=False)
    started = time.perf_counter()
    moves = 0

    for _ in range(6):
        if match.over:
            break

        decision = bot.choose(match, ClockInfo({}, 0.0))
        match.play(decision.action)
        moves += 1

    assert 0.0 <= bot.bank <= 2.0 * 0.2 + 1e-9
    assert bot.bank > 0.0           # fixed time per move: the bank is used
    # the average stays near the budget (the bank only re-spends what was saved)
    assert time.perf_counter() - started < moves * 0.2 * 1.6


def test_dev_and_cp_tokens_set_development_and_check_weights():
    from foursight.botspecs import make_factory

    bot = make_factory("placement:auto:mat1.43:temp16.8:dev1.14:cp0.64:mt1")(1)

    assert bot.params.material_weight == 1.43
    assert bot.params.temperature == 16.8
    assert bot.params.development_weight == 1.14
    assert bot.params.check_penalty == 0.64
    assert bot.savethreat          # still the default for placement:auto


def test_noescape_token_switches_the_runner_rule_off_in_quiescence():
    from foursight.botspecs import make_factory

    assert make_factory("placement:auto")(1).escape is True
    assert make_factory("placement:auto:noescape")(1).escape is False


def test_save_rule_tokens():
    from foursight.botspecs import make_factory

    plain = make_factory("placement:auto")(1)
    harder = make_factory("placement:auto:savenew:sw0.2")(1)
    old = make_factory("placement:auto:nosavenew")(1)
    nosave = make_factory("placement:auto:nosave")(1)

    assert plain.save_new is True and plain.SAVE_WEIGHT == 0.075
    assert harder.save_new is True and harder.SAVE_WEIGHT == 0.2
    assert old.save_new is False
    assert nosave.save_new is False         # nothing to penalise without the rule


def test_timed_placement_defaults_are_qevade_savenew_len60_and_all_can_be_undone():
    bot = make_factory("placement:auto")(1)
    assert (bot.qevade, bot.save_new, bot.game_length) == (True, True, 60)

    old = make_factory("placement:auto:noqevade:nosavenew:len35")(1)
    assert (old.qevade, old.save_new, old.game_length) == (False, False, 35)


def test_timed_placement_thinks_twice_as_long_by_default_and_bud1_undoes_it():
    from foursight.arena import ClockInfo, move_budget
    from foursight.match import Match
    from foursight.pieces import Color

    assert make_factory("placement:auto")(1).budget_scale == 2.0
    assert make_factory("placement:auto:bud1.5")(1).budget_scale == 1.5
    assert make_factory("placement:auto:bud1")(1).budget_scale == 1.0
    assert make_factory("placement:2")(1).budget_scale == 1.0      # not timed

    match = Match()
    clock = ClockInfo({c: 30.0 for c in Color}, 0.0)
    plain = make_factory("placement:auto:bud1")(1)._budget(match, clock)
    double = make_factory("placement:auto")(1)._budget(match, clock)
    assert double == pytest.approx(2 * plain)


def test_timed_placement_defaults_to_tm2_book_and_mat1_temp14():
    new = make_factory("placement:auto")(1)
    explicit = make_factory("placement:auto:tm2:book:mat1.0:temp14")(1)
    old = make_factory("placement:auto:notm2:nobook:mat0.25:temp10")(1)

    assert new.tm2 and new.book is not None
    assert new.params.material_weight == 1.0 and new.params.temperature == 14.0
    assert explicit.tm2 and explicit.book is not None
    assert explicit.params.material_weight == 1.0
    assert not old.tm2 and old.book is None
    assert old.params.material_weight == 0.25 and old.params.temperature == 10.0
