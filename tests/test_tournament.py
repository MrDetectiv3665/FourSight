"""
Tests for foursight.tournament. Run: python -m pytest tests/test_tournament.py -v

Games here are tiny (random bots, a few plies) and run in this process.
"""

import itertools
import random

import pytest

from foursight.ratings import RatingBook
from foursight.tournament import (
    ArenaQueue, InlineExecutor, advancing, arena_points, bracket_entrants,
    play_job, run_arena, run_bracket, spec_of, unique_names,
)


def test_arena_points_by_place():
    points = arena_points({"a": 1, "b": 2, "c": 3, "d": 4})

    assert points == {"a": 5, "b": 3, "c": 1, "d": 0}


def test_tied_places_share_the_points():
    points = arena_points({"a": 1, "b": 2.5, "c": 2.5, "d": 4})

    assert points == {"a": 5, "b": 2.0, "c": 2.0, "d": 0}


def test_a_four_way_tie_shares_everything():
    points = arena_points({n: 2.5 for n in "abcd"})

    assert all(p == pytest.approx(9 / 4) for p in points.values())


def test_unique_names():
    assert unique_names(["a", "b", "a", "a"]) == ["a", "b", "a#2", "a#3"]
    assert spec_of("a#3") == "a"


def test_queue_starts_those_with_fewest_games_and_requeues():
    queue = ArenaQueue(list("abcdefghij"), random.Random(1))

    first = set(queue.next_four().values())

    assert len(first) == 4 and first <= set("abcdefghij")
    assert len(queue.waiting) == 6 and not first & set(queue.waiting)

    queue.finished(first)
    second = set(queue.next_four().values())

    assert not second & first or len(second & first) <= 1   # others go first
    assert all(queue.played[n] <= 1 for n in "abcdefghij")


def test_a_multiple_of_four_does_not_replay_the_same_groups():
    rng = random.Random(3)
    queue = ArenaQueue(list("abcdefgh"), rng)
    groups = []

    for _ in range(12):                 # two games at a time, as in an arena
        running = [queue.next_four(), queue.next_four()]
        groups += [frozenset(g.values()) for g in running]

        for g in running:
            queue.finished(g.values())

    assert len(set(groups)) > 4         # not just the same two blocks


def test_colors_stay_even_over_many_games():
    queue = ArenaQueue(list("abcdefgh"), random.Random(5))

    for _ in range(40):
        queue.finished(queue.next_four().values())
        queue.finished(queue.next_four().values())

    for name, counts in queue.colors.items():
        assert max(counts.values()) - min(counts.values()) <= 2, (name, counts)


def test_queue_needs_four_waiting():
    queue = ArenaQueue(list("abc"), random.Random(1))

    assert not queue.can_start()


def job(**kw):
    base = {
        "seating": {"RED": "random", "BLUE": "greedy", "YELLOW": "random#2",
                    "GREEN": "greedy#2"},
        "time": "1+7", "seed": 3, "max_plies": 12, "deadline": None,
    }
    base.update(kw)

    return base


def test_play_job_returns_places_points_and_a_pgn():
    result = play_job(job())

    assert result["aborted"] is False
    assert set(result["places"]) == {"random", "greedy", "random#2", "greedy#2"}
    assert sum(result["places"].values()) == pytest.approx(10)
    assert "[Red " in result["pgn"] or "Red" in result["pgn"]


def test_play_job_aborts_after_the_deadline():
    result = play_job(job(deadline=0.0, clock=lambda: 1.0))

    assert result["aborted"] is True


def fake_clock():
    ticks = itertools.count()

    return lambda: float(next(ticks))


def test_arena_plays_games_and_ranks_by_points():
    specs = ["random", "greedy", "random", "greedy", "random", "greedy",
             "random", "greedy"]
    seen = []

    result = run_arena(
        specs, "1+7", minutes=0.2, concurrency=0, max_plies=10, seed=2,
        executor=InlineExecutor(), clock=fake_clock(),
        on_game=lambda n, r: seen.append(n),
    )

    assert len(result.games) >= 2
    assert seen == list(range(1, len(result.games) + 1))
    assert sum(s.games for s in result.standings) == 4 * len(result.games)
    totals = [s.points for s in result.standings]
    assert totals == sorted(totals, reverse=True)
    assert sum(totals) == pytest.approx(9 * len(result.games))
    assert "bot" in result.format()


def test_arena_updates_the_ratings():
    book = RatingBook()
    run_arena(["random", "greedy", "vulture", "snowball"], "1+7",
              minutes=0.1, concurrency=0, max_plies=10, seed=1,
              executor=InlineExecutor(), clock=fake_clock(), book=book)

    assert sum(e.games for e in book.entries.values()) >= 4


def test_arena_needs_four_bots():
    with pytest.raises(ValueError):
        run_arena(["random", "greedy"], minutes=1, concurrency=0)


def test_bracket_entrants_sample_or_repeat():
    rng = random.Random(0)

    assert len(set(bracket_entrants(["a"] * 40 + ["b"], 8, rng))) == 8
    assert len(bracket_entrants(["random", "greedy"], 8, rng)) == 8
    with pytest.raises(ValueError):
        bracket_entrants(["a"], 10, rng)


def test_advancing_takes_the_best_places_then_points():
    result = {"places": {"a": 2, "b": 1, "c": 3, "d": 2},
              "points": {"a": 5, "b": 9, "c": 0, "d": 7}}

    assert advancing(result, 2, random.Random(0)) == ["b", "d"]


@pytest.mark.parametrize("size, games", [(8, 3), (16, 5), (32, 8 + 4 + 1)])
def test_bracket_shapes(size, games):
    specs = ["random", "greedy", "vulture", "snowball"]

    outcome = run_bracket(specs, size, "1+7", concurrency=0, max_plies=8,
                          seed=4, executor=InlineExecutor())

    assert sum(len(r) for r in outcome["rounds"]) == games
    assert outcome["champion"] in outcome["rounds"][-1][0]["places"]
    assert len(outcome["rounds"][-1]) == 1           # a single final


def test_bracket_rounds_shrink_as_described():
    outcome = run_bracket(["random", "greedy"], 32, "1+7", concurrency=0,
                          max_plies=6, seed=1, executor=InlineExecutor())

    assert [len(r) for r in outcome["rounds"]] == [8, 4, 1]


def test_anchored_queue_puts_an_anchor_in_every_game():
    import random
    from foursight.tournament import ArenaQueue

    names = [f"b{i}" for i in range(20)] + ["placement:a", "placement:b"]
    queue = ArenaQueue(names, random.Random(3), anchors=["placement:a",
                                                         "placement:b"])
    played = {"placement:a": 0, "placement:b": 0}

    for _ in range(30):
        assert queue.can_start()
        four = list(queue.next_four().values())
        assert len(set(four)) == 4
        assert any(n.startswith("placement") for n in four)

        for n in four:
            if n in played:
                played[n] += 1

        queue.finished(four)

    assert min(played.values()) >= 10       # shared fairly


def test_anchored_queue_waits_when_no_anchor_is_free():
    import random
    from foursight.tournament import ArenaQueue

    queue = ArenaQueue(["a", "b", "c", "d", "e"], random.Random(1),
                       anchors=["e"])
    queue.waiting.remove("e")                # the anchor is in a game
    assert not queue.can_start()


def test_migrate_ratings_renames_the_save_default():
    import importlib.util, os

    path = os.path.join(os.path.dirname(__file__), "..", "tools",
                        "migrate_ratings.py")
    spec = importlib.util.spec_from_file_location("migrate_ratings", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.new_name("placement:auto") == "placement:auto:nosave"
    assert mod.new_name("placement:auto:saveall") == "placement:auto"
    assert mod.new_name("placement:auto:tm2") == "placement:auto:tm2:nosave"
    assert (mod.new_name("placement:auto:tm2:saveall:book")
            == "placement:auto:tm2:book")
    assert mod.new_name("placement:auto:save") == "placement:auto:save"
    assert mod.new_name("phase") == "phase"


def test_defaults_migration_names_keep_the_old_behaviour():
    import importlib.util, os

    path = os.path.join(os.path.dirname(__file__), "..", "tools",
                        "migrate_ratings_defaults.py")
    spec = importlib.util.spec_from_file_location("migrate_defaults", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.new_name("placement:auto:tm2:book:mat1.0:temp14") == "placement:auto"
    assert (mod.new_name("placement:auto")
            == "placement:auto:notm2:nobook:mat0.25:temp10")
    assert (mod.new_name("placement:auto:mat1.0:temp14")
            == "placement:auto:notm2:nobook")
    assert (mod.new_name("placement:auto:book")
            == "placement:auto:notm2:mat0.25:temp10")
    assert mod.new_name("phase") == "phase"


def test_reuse_puts_the_same_four_bots_in_every_game_at_once():
    from foursight.tournament import ArenaQueue

    names = ["a", "b", "c", "d"]
    queue = ArenaQueue(names, random.Random(0), reuse=True)
    seatings = []

    for _ in range(4):                      # four games started together
        assert queue.can_start()
        seatings.append(queue.next_four())

    assert all(sorted(s.values()) == names for s in seatings)
    # the colours go round: nobody has the same seat twice in four games
    for name in names:
        assert sorted(s_color for s in seatings
                      for s_color, n in s.items() if n == name) \
            == sorted(set(c for s in seatings for c in s))

    assert queue.can_start()                # and four more could start
    queue.finished(names)                   # a finished game changes nothing
    assert sorted(queue.waiting) == names


def test_without_reuse_four_bots_play_one_game_at_a_time():
    from foursight.tournament import ArenaQueue

    queue = ArenaQueue(["a", "b", "c", "d"], random.Random(0))
    queue.next_four()

    assert not queue.can_start()


def test_arena_with_reuse_plays_games():
    result = run_arena(
        ["random", "greedy", "vulture", "snowball"], "1+7", minutes=0.2,
        concurrency=0, max_plies=10, seed=3, executor=InlineExecutor(),
        clock=fake_clock(), reuse=True,
    )

    assert len(result.games) >= 2
    assert all(s.games == len(result.games) for s in result.standings)
