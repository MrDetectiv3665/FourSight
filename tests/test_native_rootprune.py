"""`rootprune`: two-player root pruning in the native search (experimental,
off by default). Against the unpruned search: every score called exact is the
unpruned score, the best score and the best moves are the same, a cut-off
move is really below the best, nothing changes when the flag is off or the
position is not a cuttable two-player one, and cut-off numbers never reach
the consumers that read scores as numbers."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from foursight import native  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402

pytestmark = pytest.mark.skipif(
    not native.available() or not hasattr(native.load(), "fs_set_rootprune"),
    reason="native library with root pruning not built")

TWO = ("data/games/game_93170298.txt", 162)       # two players, totals sum -3
UNCUT = ("data/games/game_100907832.txt", 192)    # two players, totals sum -3.97
SAFE = ("data/games/game_111892535.txt", 387)    # prunes, savethreat leaves it be
THREE = ("data/games/game_101044784.txt", 210)    # three players


def searched(pos, depth, bounds):
    import native_check_m3 as m3

    bot, match, game, moves = m3.setup(*pos)
    ng = native.NativeGame(game)
    ng.sync(game)
    scores, stats = ng.score_root(moves, depth, 0.0, bounds)

    return scores, ng.last_exact, stats["nodes"], game, moves, match, ng


def test_token_sets_the_flag_and_default_is_off():
    assert make_factory("placement:auto:rootprune")(1).root_prune is True
    assert make_factory("placement:auto")(1).root_prune is False


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_exact_scores_and_best_moves_agree_and_bounds_are_below_best(depth):
    full, none, n_full, *_ = searched(TWO, depth, False)
    cut, exact, n_cut, *_ = searched(TWO, depth, True)

    assert none is None and exact is not None and len(exact) == len(full)
    assert exact.count(False) > 0                       # it did prune
    assert n_cut < n_full

    best = max(full)
    assert max(cut) == best                            # same best score
    assert {i for i, x in enumerate(full) if x == best} == \
        {i for i, x in enumerate(cut) if x == best}

    for a, b, ok in zip(full, cut, exact):
        if ok:
            assert a == b                              # exact means exact
        else:
            assert a <= best - 0.001 + 1e-9            # truly below the best
            assert b < best                            # and reported below it


def test_flag_off_changes_nothing():
    a, ea, na, *_ = searched(TWO, 3, False)
    b, eb, nb, *_ = searched(TWO, 3, False)

    assert a == b and na == nb and ea is None and eb is None


@pytest.mark.parametrize("pos", [THREE, UNCUT])
def test_inert_outside_cuttable_two_player_positions(pos):
    full, _, n_full, game, *_ = searched(pos, 3, False)
    cut, exact, n_cut, *_ = searched(pos, 3, True)

    assert pos is UNCUT or len(game.active_players) >= 3
    assert cut == full and n_cut == n_full
    assert exact is not None and all(exact)


def test_player_never_reads_a_cut_off_number():
    import native_check_m3 as m3

    path, count = SAFE
    bot, match, game, moves = m3.setup(path, count)
    nb = make_factory("placement:auto:rootprune:native")(1)
    nb._prepare(match)
    nb._native_sync(game)
    assert nb._native_q is not None
    scores = nb._root_scores(game, moves, 4)

    assert nb.savethreat                       # the default adjustments are on
    assert nb.last_exact is not None and not all(nb.last_exact)
    assert nb.rp_calls == 1 and nb.rp_bounds == nb.last_exact.count(False)

    # the pick is among exact scores, even if a cut-off number were higher
    fake = list(scores)
    i = nb.last_exact.index(False)
    fake[i] = max(scores) + 5.0
    assert nb._pick(moves, fake, nb.last_exact) is not moves[i]

    # the same player, flag off: exact scores equal the pruned exact ones
    ref = make_factory("placement:auto:native")(1)
    ref._prepare(match)
    ref._native_sync(game)
    plain = ref._root_scores(game, moves, 4)

    assert ref.last_exact is None
    assert [s for s, ok in zip(scores, nb.last_exact) if ok] == \
        [s for s, ok in zip(plain, nb.last_exact) if ok]


@pytest.mark.parametrize("token", ["mate1", "cash", "fork"])
def test_consumers_of_exact_scores_turn_pruning_off(token):
    import native_check_m3 as m3

    path, count = TWO
    _, match, game, moves = m3.setup(path, count)
    bot = make_factory(f"placement:auto:rootprune:native:{token}")(1)
    bot._prepare(match)
    bot._native_sync(game)

    if not getattr(bot, token):
        pytest.skip(f"spec token {token} sets no attribute")

    bot._root_scores(game, moves, 2)
    assert bot.rp_calls == 0 and bot.last_exact is None


def test_python_search_ignores_the_flag():
    import native_check_m3 as m3

    path, count = TWO
    _, match, game, moves = m3.setup(path, count)
    bot = make_factory("placement:auto:rootprune:nonative")(1)
    bot._prepare(match)
    scores = bot._root_scores(game, moves, 2)

    assert bot.last_exact is None and bot.rp_calls == 0
    assert len(scores) == len(moves)


def test_cuts_safe_follows_the_additive_adjustments():
    from foursight.arena import SearchPlayer as P

    raw = [-1.5, -1.6, -1.9]
    exact = [True, True, False]

    assert P._cuts_safe(raw, raw, exact)                    # no adjustment
    assert P._cuts_safe(raw, [-1.5004, -1.6, -1.9], exact)  # still above best - 0.001
    assert not P._cuts_safe(raw, [-1.7, -1.6, -1.9], exact)  # best penalised more
    # the best loses 0.5, the cut-off move is untouched: it may now be best
    assert not P._cuts_safe(raw, [-2.0, -2.1, -1.9], exact)
    # a bonus on the cut-off move itself
    assert not P._cuts_safe(raw, [-1.5, -1.6, -1.4], exact)
    assert P._cuts_safe(raw, raw, [True, True, True])


def test_pruned_player_picks_what_the_unpruned_player_picks():
    import equiv_check as eq
    import native_check_m3 as m3

    positions = [TWO] + [p for p in list(eq.positions(1, 7))[:6]]
    seen = cutting = 0

    for path, count in positions:
        made = m3.setup(path, count)

        if made is None:
            continue

        _, match, game, moves = made
        out = {}

        for spec in ("placement:auto:native", "placement:auto:native:rootprune"):
            bot = make_factory(spec)(1)
            bot._prepare(match)
            bot._native_sync(game)

            if bot._native_q is None:
                break

            scores = bot._root_scores(game, moves, 3)
            ok = bot.last_exact or [True] * len(moves)
            top = max(s for s, k in zip(scores, ok) if k)
            out[spec] = {i for i, (s, k) in enumerate(zip(scores, ok))
                         if k and s == top}
            cutting += bot.rp_bounds

        if len(out) == 2:
            a, b = out.values()
            assert a == b
            seen += 1

    assert seen >= 3 and cutting > 0


def test_an_adjustment_that_could_lift_a_cut_off_move_forces_an_exact_search():
    import native_check_m3 as m3

    path, count = TWO         # the best move leaves a piece hanging: -0.075
    _, match, game, moves = m3.setup(path, count)
    out = {}

    for spec in ("placement:auto:native", "placement:auto:native:rootprune"):
        bot = make_factory(spec)(1)
        bot._prepare(match)
        bot._native_sync(game)
        out[spec] = (bot._root_scores(game, moves, 3), bot)

    plain, pruned = out["placement:auto:native"], out["placement:auto:native:rootprune"]
    assert pruned[1].rp_reruns == 1 and pruned[1].last_exact is None
    assert pruned[0] == plain[0]
