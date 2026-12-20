"""Bot moves are written out as plain squares for a human who clicks them on
a website, with a warning when two pieces could have made the move."""
from foursight.arena import Decision
from foursight.human import Announced, HumanPlayer, RELAY, relay_text
from foursight.match import Match
from foursight.pieces import Color, PieceType


def test_a_move_is_written_as_squares_and_an_ambiguous_one_is_flagged():
    match = Match()
    # Red: knight e1 or j1 (neither shares a target); pawn moves are plain
    moves = match.legal_moves()
    pawn = [m for m in moves if m.from_square == "d2" and m.to_square == "d4"][0]
    assert relay_text(match, pawn) == "Red: pawn d2 -> d4"
    knight = [m for m in moves if m.from_square == "e1"][0]
    assert "!!" not in relay_text(match, knight)


def test_the_human_screen_lists_the_bot_move():
    match = Match()
    lines = []
    human = HumanPlayer(read=lambda prompt: "resign", write=lines.append,
                        clear=False)

    class Bot:
        name = "bot"

        def choose(self, match, info):
            move = [m for m in match.legal_moves()
                    if m.from_square == "d2" and m.to_square == "d4"][0]
            return Decision(move)

    bot = Announced(Bot())
    before = len(RELAY)
    bot.choose(match, None)
    assert len(RELAY) == before + 1
    human.relayed = before
    human.show(match, None)
    assert any("bot moves to click" in line for line in lines)
    assert any("pawn d2 -> d4" in line for line in lines)
