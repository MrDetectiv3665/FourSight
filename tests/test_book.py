from foursight.book import Book, canonical, to_red_frame
from foursight.botspecs import make_factory
from foursight.match import Match
from foursight.pieces import Color


def test_seats_map_onto_the_red_frame():
    # the same opening pawn push, seen from each seat
    assert to_red_frame(Color.RED, "f2") == "f2"
    pushes = {
        Color.RED: ("f2", "f3"), Color.BLUE: ("b9", "c9"),
        Color.YELLOW: ("i13", "i12"), Color.GREEN: ("m6", "l6"),
    }
    seen = set()

    for color, (a, b) in pushes.items():
        seen.add((to_red_frame(color, a), to_red_frame(color, b)))

    assert len(seen) == 1


def test_book_counts_and_bonus():
    book = Book.default()
    match = Match(walking_king_random=False)
    move = next(m for m in match.legal_moves()
                if (m.from_square, m.to_square) == ("h2", "h3"))

    assert canonical(Color.RED, move) == ("h2", "h3")
    assert book.bonus(Color.RED, move) > 0


def test_book_token_builds_a_player_with_the_book():
    assert make_factory("placement:auto:book")(1).book is not None
    assert make_factory("placement:auto:nobook")(1).book is None
    assert make_factory("placement:auto")(1).book is not None
