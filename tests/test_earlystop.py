from foursight.earlystop import comparison_decided, side_decided
from foursight.match import Match
from foursight.pieces import Color

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


def eliminated_pair():
    match = Match()
    match._eliminate(Y, "checkmate")
    match._eliminate(G, "checkmate")
    return match


def test_decided_when_the_losers_are_out_and_cannot_catch_up():
    match = eliminated_pair()
    match.points = {R: 50, B: 40, Y: 10, G: 12}

    assert side_decided(match, [R, B], [Y, G])
    assert comparison_decided(match, [R, B], [Y, G]) == "a"
    assert comparison_decided(match, [Y, G], [R, B]) == "b"


def test_a_walking_king_can_still_win_20_for_a_mate():
    match = eliminated_pair()
    match.walking.append(G)
    match.points = {R: 50, B: 31, Y: 10, G: 12}       # 12 + 20 = 32 > 31

    assert not side_decided(match, [R, B], [Y, G])

    match.points[B] = 33
    assert side_decided(match, [R, B], [Y, G])


def test_not_decided_with_everyone_in_and_material_on_the_board():
    match = Match()
    match.points = {R: 60, B: 55, Y: 10, G: 10}

    # a lead of 45 is nothing against ~190 points of material and mates
    assert comparison_decided(match, [R, B], [Y, G]) is None


def test_ties_are_not_decided():
    match = eliminated_pair()
    match.points = {R: 20, B: 20, Y: 20, G: 5}

    assert not side_decided(match, [R, B], [Y, G])
