"""Continue a game from the website's own log."""
import os

from foursight.pieces import Color, PieceType
from foursight.resume import melee_compact_moves, replay

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(HERE, "data", "melee_yellow_1_site.txt")).read()


def test_the_compact_log_is_read_square_by_square():
    moves = melee_compact_moves(LOG)
    assert len(moves) == 18 * 4 + 2
    assert moves[:4] == [("f2", "f3", ""), ("b4", "d4", ""),
                         ("j14", "k12", ""), ("m10", "k10", "")]
    assert ("n8", "n10", "") in moves        # a castle is a king move


def test_the_site_position_is_replayed_and_is_yellows_turn():
    match = replay(melee_compact_moves(LOG))
    assert match.ply == 74
    assert match.turn is Color.YELLOW
    knights = sorted(p.square for p in match.game.board._pieces.values()
                     if p.color is Color.YELLOW
                     and p.type is PieceType.KNIGHT)
    # FourSight's own board had knights on f11 and h10; on the site the
    # e14 knight went to f12 (not d12) and Blue's Bb8-f12 took it
    assert knights == ["f11"]


def test_castle_written_as_the_king_moving_two_squares():
    """Yellow's O-O in melee_blue_3 (round 29) is also accepted as g14-e14."""
    from foursight.replay import parse_move
    from tools.blunder_suite import position

    with open("tests/data/melee_blue_3.txt") as f:
        text = f.read()

    m = position(text, (29 - 1) * 4 + 2)
    for token in ("O-O", "Kg14-e14", "g14-e14", "g14e14"):
        try:
            move = parse_move(m, token)
        except ValueError:
            assert token == "g14e14"       # no separator is not this notation
            continue

        assert move.is_castle and move.to_square == "e14"


def test_the_site_log_with_one_move_per_line_is_read():
    """The other layout of the site's log: the round number on its own line,
    then one move per line (eliminated players simply have none)."""
    from foursight.resume import melee_compact_moves

    text = "1\ne2e4\nb11c11\nj14k12\nm11k11\n2\nd2d3\nb5c5\n"
    assert melee_compact_moves(text) == [
        ("e2", "e4", ""), ("b11", "c11", ""), ("j14", "k12", ""),
        ("m11", "k11", ""), ("d2", "d3", ""), ("b5", "c5", "")]


def test_a_game_with_two_players_out_can_be_continued():
    """Blue and Green are mated in melee_yellow_3_site (one move a line);
    the bots carry on from there and the points are kept."""
    from foursight.arena import play_game
    from foursight.botspecs import make_factory
    from foursight.pieces import Color
    from foursight.resume import melee_compact_moves, replay

    with open("tests/data/melee_yellow_3_site.txt") as f:
        before = replay(melee_compact_moves(f.read()))

    assert [c.name for c in before.game.active_players] == ["RED", "YELLOW"]
    players = {c: make_factory("placement:auto:nobook:mt0.05")(i)
               for i, c in enumerate(Color)}
    out = play_game(players, None, max_plies=before.ply + 3,
                    game=before.game, points=dict(before.points),
                    ply=before.ply, notation=list(before.notation))
    assert out.match.ply == before.ply + 3
    assert out.match.points[Color.BLUE] == before.points[Color.BLUE]
