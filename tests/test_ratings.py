"""Tests for foursight.ratings. Run: python -m pytest tests/test_ratings.py -v"""

import json

import pytest

from foursight.ratings import (
    START_RATING, START_RD, RatingBook, glicko_update,
)


def test_glickmans_worked_example():
    # From the Glicko paper: 1500 / RD 200 against three opponents.
    rating, rd = glicko_update(1500, 200, [
        (1400, 30, 1.0), (1550, 100, 0.0), (1700, 300, 0.0),
    ])

    assert rating == pytest.approx(1464.1, abs=0.1)
    assert rd == pytest.approx(151.4, abs=0.1)


def test_no_games_leave_a_rating_unchanged():
    assert glicko_update(1600, 90, []) == (1600, 90)


def test_new_players_start_at_1500_with_rd_120():
    book = RatingBook()

    assert book.get("a").rating == START_RATING == 1500
    assert book.get("a").rd == START_RD == 120


def test_a_four_player_game_moves_ratings_by_placement():
    book = RatingBook()
    book.record_game({"a": 1, "b": 2, "c": 3, "d": 4})

    ratings = [book.get(n).rating for n in "abcd"]

    assert ratings == sorted(ratings, reverse=True)
    assert ratings[0] > 1500 > ratings[3]
    assert sum(ratings) == pytest.approx(6000, abs=1e-6)   # even field: zero-sum


def test_tied_players_move_together():
    book = RatingBook()
    book.record_game({"a": 1, "b": 2.5, "c": 2.5, "d": 4})

    assert book.get("b").rating == pytest.approx(book.get("c").rating)


def test_a_game_lowers_the_uncertainty_and_counts():
    book = RatingBook()
    book.record_game({"a": 1, "b": 2, "c": 3, "d": 4})

    assert book.get("a").rd < 120
    assert book.get("a").games == 1


def test_rd_never_falls_below_the_floor():
    book = RatingBook(rd_floor=100)

    for _ in range(40):
        book.record_game({"a": 1, "b": 2, "c": 3, "d": 4})

    assert book.get("a").rd >= 100


def test_a_win_over_a_stronger_player_is_worth_more():
    strong = RatingBook()
    strong.get("x").rating = 1800
    strong.record_game({"a": 1, "x": 2, "b": 3, "c": 4})

    weak = RatingBook()
    weak.get("x").rating = 1200
    weak.record_game({"a": 1, "x": 2, "b": 3, "c": 4})

    assert strong.get("a").rating > weak.get("a").rating


def test_save_and_load_round_trip(tmp_path):
    path = str(tmp_path / "ratings.json")
    book = RatingBook(path)
    book.record_game({"a": 1, "b": 2, "c": 3, "d": 4})
    book.save()

    again = RatingBook.load(path)

    assert again.get("a").rating == pytest.approx(book.get("a").rating, abs=1e-2)
    assert again.get("d").games == 1
    assert json.load(open(path))["a"]["games"] == 1


def test_rd_grows_with_the_days_away_when_asked():
    now = [1_000_000.0]
    book = RatingBook(rd_growth_per_day=10, clock=lambda: now[0])
    book.record_game({"a": 1, "b": 2, "c": 3, "d": 4})
    rd_after = book.get("a").rd
    now[0] += 30 * 86400

    assert book._rd_now(book.get("a")) > rd_after + 100


def test_leaderboard_lists_best_first():
    book = RatingBook()
    book.record_game({"a": 4, "b": 3, "c": 2, "d": 1})

    names = [row[0] for row in book.leaderboard()]

    assert names == ["d", "c", "b", "a"]
    assert "player" in book.format_leaderboard()


def test_ratings_saved_under_an_old_bot_name_carry_over(tmp_path):
    import json

    path = tmp_path / "r.json"
    path.write_text(json.dumps({
        "revenge": {"rating": 1422.0, "rd": 51.0, "games": 16,
                    "last_played": None}
    }))
    book = RatingBook.load(str(path))

    assert book.get("revenant").rating == 1422.0
