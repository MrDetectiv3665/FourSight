"""`fastwin`: among moves that all win outright, play the fastest."""
from foursight.botspecs import make_factory


def test_fastwin_token_parses():
    b = make_factory("placement:auto:exactend:fastwin")(1)
    assert b.fastwin is True
    assert make_factory("placement:auto")(1).fastwin is False
