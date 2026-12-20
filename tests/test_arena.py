"""Tests for foursight.arena. Run: python -m pytest tests/test_arena.py -v"""

from foursight.arena import (
    Decision, GreedyPlayer, RandomPlayer, SearchPlayer, cyclic_seatings,
    play_game, run_series,
)
from foursight.clock import TimeControl
from foursight.match import move_key
from foursight.pieces import Color

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
TC = TimeControl.parse("1|7")


def randoms(seed=0):
    return {c: RandomPlayer(seed + i) for i, c in enumerate((R, B, Y, G))}


def fake_clock():
    return 0.0           # no wall-clock time passes


def test_random_game_terminates_with_valid_result():
    outcome = play_game(randoms(), TC, max_plies=200, clock=fake_clock)
    result = outcome.result

    assert result is not None
    assert result.plies <= 200
    assert abs(sum(result.placements.values()) - 10) < 1e-9


def test_games_are_deterministic_with_the_same_seeds():
    a = play_game(randoms(5), TC, max_plies=120, clock=fake_clock).result
    b = play_game(randoms(5), TC, max_plies=120, clock=fake_clock).result

    assert a.points == b.points and a.plies == b.plies


def test_max_plies_ends_the_game():
    outcome = play_game(randoms(), TC, max_plies=10, clock=fake_clock)

    assert outcome.result.reason == "max_plies"
    assert outcome.result.plies == 10


class Slow:
    def choose(self, match, info):
        return Decision(match.legal_moves()[0], elapsed=999)


def test_player_who_runs_out_of_time_is_eliminated():
    players = randoms()
    players[B] = Slow()

    outcome = play_game(players, TC, max_plies=30, clock=fake_clock)

    assert outcome.match.eliminated[B] == "flag"
    assert outcome.match.turn != B


class Cheater:
    def choose(self, match, info):
        from foursight.movegen import generate_moves
        board = match.game.board
        for piece in board.pieces_of_color(R):
            moves = generate_moves(board, piece)
            if moves:
                return Decision(moves[0])


def test_illegal_move_eliminates_the_player():
    players = randoms()
    players[B] = Cheater()           # moves a red piece on blue's turn

    outcome = play_game(players, TC, max_plies=30, clock=fake_clock)

    assert outcome.match.eliminated[B] == "illegal_move"


def test_unallowed_claim_win_counts_as_illegal():
    class Claimer:
        def choose(self, match, info):
            return Decision("claim_win")

    players = randoms()
    players[R] = Claimer()

    outcome = play_game(players, TC, max_plies=30, clock=fake_clock)

    assert outcome.match.eliminated[R] == "illegal_move"


def test_resign_action():
    class Quitter:
        def choose(self, match, info):
            return Decision("resign")

    players = randoms()
    players[G] = Quitter()

    outcome = play_game(players, TC, max_plies=30, clock=fake_clock)

    assert outcome.match.eliminated[G] == "resign"


def test_greedy_player_wins_material_over_random_play():
    players = {R: GreedyPlayer(1), B: RandomPlayer(2),
               Y: RandomPlayer(3), G: RandomPlayer(4)}
    total = 0

    for seed in range(4):
        players[R] = GreedyPlayer(seed)
        outcome = play_game(players, TC, max_plies=150, clock=fake_clock)
        total += outcome.result.points[R]

    assert total > 0


def test_search_player_returns_a_legal_move():
    from foursight.match import Match

    match = Match()
    decision = SearchPlayer(depth=1).choose(match, None)

    assert move_key(decision.action) in {move_key(m) for m in match.legal_moves()}


def test_search_player_game_runs_a_few_plies():
    players = {R: SearchPlayer(1, 1), B: RandomPlayer(2),
               Y: RandomPlayer(3), G: RandomPlayer(4)}

    outcome = play_game(players, TC, max_plies=12, clock=fake_clock)

    assert outcome.result.plies <= 12


def test_cyclic_seatings_put_everyone_in_every_seat_once():
    seatings = cyclic_seatings(["a", "b", "c", "d"])

    assert len(seatings) == 4

    for color in (R, B, Y, G):
        assert sorted(s[color] for s in seatings) == ["a", "b", "c", "d"]


def test_series_summary_placements_average_two_and_a_half():
    entrants = {n: (lambda seed: RandomPlayer(seed)) for n in "abcd"}

    summary = run_series(
        entrants, cyclic_seatings(list(entrants)), TC,
        games_per_seating=1, seed=3, max_plies=80,
    )

    assert sum(s["games"] for s in summary.values()) == 16
    assert abs(sum(s["avg_placement"] for s in summary.values()) - 10) < 1e-9
