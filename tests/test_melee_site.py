"""The Melee page helpers (no browser needed)."""
import pytest

from foursight.match import Match
from foursight import melee_site as ms


def test_red_at_the_bottom_matches_the_live_page():
    # seen on the site: Red's pawns on ligne 12, columns 3-10; e2 -> (12, 4)
    assert ms.xy_to_cell(*ms.square_to_xy("e2"), 0) == (12, 4)
    assert ms.xy_to_cell(*ms.square_to_xy("e4"), 0) == (10, 4)
    match = Match()
    red = {(l, c) for camp, l, c in ms.start_layout(match) if camp == "red"}
    assert red == {(l, c) for l in (12, 13) for c in range(3, 11)}


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_rotation_is_found_and_squares_round_trip(rotation):
    match = Match()
    dom = []

    for piece in match.game.board.pieces():
        x, y = ms.square_to_xy(piece.square)
        dom.append((piece.color.name.lower(), *ms.xy_to_cell(x, y, rotation)))

    assert ms.find_rotation(match, dom) == rotation

    for square in ("e2", "n14", "a1", "k9", "d14"):
        cell = ms.xy_to_cell(*ms.square_to_xy(square), rotation)
        assert ms.cell_to_square(*cell, rotation) == square


def test_a_wrong_start_is_refused():
    match = Match()
    dom = [("red", 0, 0)]

    with pytest.raises(ValueError):
        ms.find_rotation(match, dom)


def test_feed_and_clock_parsing():
    text = "\n1\ne2e4\nb9d9\nd13d11\nm11k11\n2\nk2k4\nj13=Q\nTake back the move"
    assert ms.parse_feed(text) == [("e2", "e4"), ("b9", "d9"), ("d13", "d11"),
                                   ("m11", "k11"), ("k2", "k4")]
    assert ms.parse_feed("n10k8Q\na1b14") == [("n10", "k8"), ("a1", "b14")]
    assert ms.parse_clock("1:04") == 64.0
    assert ms.parse_clock("0:09.5") == 9.5
    assert ms.parse_clock("--") is None


def test_the_page_script_reads_capture_targets_too():
    # the site marks a capture with `cible-prise`, a quiet move with `cible`
    assert "cible-prise" in ms.PAGE_JS and ".marque.cible," in ms.PAGE_JS
