"""Tests for foursight.human (scripted input, no keyboard needed)."""

from foursight.arena import RandomPlayer, play_game
from foursight.human import HumanPlayer, render_board
from foursight.match import Match
from foursight.pieces import Color

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN


def scripted(lines):
    it = iter(lines)
    out = []

    def read(prompt):
        out.append(prompt)

        try:
            return next(it)
        except StopIteration:
            raise EOFError

    return read, out


def test_board_text_has_every_rank_and_the_starting_pieces():
    text = render_board(Match())

    assert text.count("\n") == 14                 # 14 ranks + file labels
    assert " rK " in text and " bQ " in text and " yK " in text
    assert text.splitlines()[-1].split() == list("abcdefghijklmn")


def test_human_plays_a_typed_move():
    read, _ = scripted(["h2-h3"])
    shown = []
    human = HumanPlayer(read=read, write=shown.append)
    match = Match()

    decision = human.choose(match, None)

    assert (decision.action.from_square, decision.action.to_square) == ("h2", "h3")


def test_human_is_told_when_a_move_is_illegal_and_asked_again():
    read, _ = scripted(["h2-h9", "nonsense", "d2-d4"])
    shown = []
    human = HumanPlayer(read=read, write=shown.append)

    decision = human.choose(Match(), None)

    assert decision.action.to_square == "d4"
    assert sum("not a legal move" in s or "cannot read" in s for s in shown) == 2


def test_resign_and_end_of_input_resign():
    for lines in (["resign"], []):
        read, _ = scripted(lines)
        human = HumanPlayer(read=read, write=lambda s: None)

        assert human.choose(Match(), None).action == "resign"


def test_claim_is_refused_when_not_allowed():
    read, _ = scripted(["claim", "resign"])
    shown = []
    human = HumanPlayer(read=read, write=shown.append)

    human.choose(Match(), None)

    assert any("cannot claim" in s for s in shown)


def test_a_full_game_with_a_human_seat():
    read, _ = scripted(["h2-h3", "d2-d4", "resign"])
    human = HumanPlayer(read=read, write=lambda s: None)
    players = {R: human, B: RandomPlayer(1), Y: RandomPlayer(2),
               G: RandomPlayer(3)}

    outcome = play_game(players, None, max_plies=60)

    assert outcome.match.eliminated[R] == "resign"
    assert outcome.match.notation[0] == (R, "h2-h3")


def test_it_lists_what_the_others_played():
    read, _ = scripted(["h2-h3", "d2-d4"])
    shown = []
    human = HumanPlayer(read=read, write=shown.append)
    players = {R: human, B: RandomPlayer(1), Y: RandomPlayer(2),
               G: RandomPlayer(3)}

    play_game(players, None, max_plies=6)

    assert any("since your last move" in s for s in shown)


def test_paused_bot_waits_then_reports_its_move():
    from foursight.arena import RandomPlayer
    from foursight.human import Paused

    waited, said = [], []
    bot = Paused(RandomPlayer(1), wait=lambda prompt: waited.append(prompt),
                 write=said.append)
    match = Match()

    decision = bot.choose(match, None)

    assert len(waited) == 1 and "space" in waited[0]
    assert said and said[0].startswith("  Red plays ")
    assert decision.elapsed is not None
    assert bot.name == "Random"


def test_clear_mode_shows_one_screen_with_all_moves_then_the_board():
    from foursight.arena import RandomPlayer
    from foursight.human import CLEAR

    read, _ = scripted(["h2-h3", "d2-d4"])
    shown = []
    human = HumanPlayer(read=read, write=shown.append, clear=True)
    players = {R: human, B: RandomPlayer(1), Y: RandomPlayer(2),
               G: RandomPlayer(3)}

    play_game(players, None, max_plies=6)

    screens = [s for s in shown if s.startswith(CLEAR)]
    assert len(screens) >= 2
    assert screens[0].startswith(CLEAR + "Moves so far: 0")
    assert screens[1].startswith(CLEAR + "Moves so far: 4")
    # the board follows the log, and the old per-move header is gone
    assert any(s.startswith("14 ") for s in shown)
    assert not any("since your last move:\n" in s for s in shown)


def test_log_lists_each_move_with_its_colour():
    from foursight.human import render_log
    from foursight.match import Match

    match = Match()
    match.play(next(m for m in match.legal_moves() if m.from_square == "h2" and m.to_square == "h3"))
    text = render_log(match)

    assert text.splitlines()[0] == "Moves so far: 1"
    assert "R h2-h3" in text
