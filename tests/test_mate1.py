"""mate1: in a sure win a checkmate that scores within the margin of the best
move is lifted to just above it; nothing else changes."""

from foursight.botspecs import make_factory


class FakeMove:
    def __init__(self, name):
        self.name = name


def test_spec_tokens():
    assert make_factory("placement:auto")(1).mate1 == 0.0
    assert make_factory("placement:auto:mate1")(1).mate1 == 0.03
    assert make_factory("placement:auto:mate1x0.03")(1).mate1 == 0.03


def test_lifts_only_mates_within_margin_in_a_sure_win(monkeypatch):
    import foursight.arena as arena

    class G:
        turn = "me"
        made = []

        def make_move(self, m):
            self.made.append(m)

        def undo_move(self):
            self.made.pop()

    mating = {"mate", "far_mate"}
    monkeypatch.setattr(
        arena, "mated_by_last_move",
        lambda g, me: ["blue"] if g.made[-1].name in mating else [])
    bot = make_factory("placement:auto:mate1")(1)
    moves = [FakeMove(n) for n in ("quiet", "mate", "far_mate", "other")]
    scores = [-0.9993, -1.0002, -1.05, -1.001]
    out = bot._mate1_adjust(G(), moves, scores)

    assert out[0] == scores[0]
    assert out[1] > scores[0]                  # lifted just above the best
    assert out[2] == scores[2]                 # too far below
    assert out[3] == scores[3]                 # not a mate


def test_not_in_a_sure_win(monkeypatch):
    import foursight.arena as arena

    monkeypatch.setattr(arena, "mated_by_last_move", lambda g, me: ["x"])
    bot = make_factory("placement:auto:mate1")(1)

    class G:
        turn = "me"

        def make_move(self, m):
            pass

        def undo_move(self):
            pass

    scores = [-1.5, -1.505]

    assert bot._mate1_adjust(G(), [FakeMove("a"), FakeMove("b")],
                             scores) == scores
