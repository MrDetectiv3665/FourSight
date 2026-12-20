"""`book2`: the opening bonus is the chance that strong players made the move
after this seat's own earlier moves, not a flat count."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from foursight.book import BONUS_OWN, Book, canonical  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.pieces import Color  # noqa: E402


def test_probabilities_of_the_legal_moves_sum_to_at_most_one():
    book = Book.default()
    match = Match(walking_king_random=False)
    total = sum(book.probability(Color.RED, m, []) for m in match.legal_moves())

    assert 0.5 < total <= 1.0 + 1e-9


def test_a_longer_history_changes_the_distribution():
    book = Book.default()
    match = Match(walking_king_random=False)
    first = next(m for m in match.legal_moves()
                 if (m.from_square, m.to_square) == ("j1", "i3"))
    flat = {canonical(Color.RED, m): book.probability(Color.RED, m, [])
            for m in match.legal_moves()}
    after = book.probability(Color.RED, next(
        m for m in match.legal_moves()
        if (m.from_square, m.to_square) == ("e1", "d3")), [canonical(Color.RED, first)])

    assert after > flat[("e1", "d3")]


def test_bonus_is_small_and_not_flat():
    book = Book.default()
    match = Match(walking_king_random=False)
    bonuses = [book.bonus_own(Color.RED, m, []) for m in match.legal_moves()]

    assert max(bonuses) <= BONUS_OWN * 0.5
    assert min(bonuses) >= 0.0
    assert len({round(b, 6) for b in bonuses}) > 5     # unlike the flat count, which saturates


def test_the_token_is_read_and_the_default_is_unchanged():
    assert make_factory("placement:auto:book2")(1).book2 is True
    assert make_factory("placement:auto")(1).book2 is False


def test_book2_search_plays_a_legal_opening_move():
    match = Match(walking_king_random=False)
    player = make_factory("placement:auto:book2:mt0.3")(1)
    decision = player.choose(match, None)

    assert decision.action in match.legal_moves()
