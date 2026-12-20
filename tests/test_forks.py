"""
Tests for foursight.forks: a fork must GUARANTEE material.

Run from the project root:  python -m pytest tests/test_forks.py -v
"""

from foursight import forks
from foursight.pieces import Color, PieceType
from foursight.rules import generate_all_legal_moves
from tests.test_quiescence import game_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType

# Red's king is walled in (nobody can check it), the others' kings are far
# from every line used below; Green's is boxed in by its own pawns.
KINGS = [(R, P.KING, "h1"), (R, P.PAWN, "g2"), (R, P.PAWN, "h2"),
         (R, P.PAWN, "i2"), (R, P.ROOK, "i1"), (B, P.KING, "a8"),
         (Y, P.KING, "j14"), (G, P.KING, "n10"), (G, P.PAWN, "m9"),
         (G, P.PAWN, "m10"), (G, P.PAWN, "m11"), (G, P.PAWN, "n9"),
         (G, P.PAWN, "n11")]


def mv(game, a, b):
    for m in generate_all_legal_moves(game, game.turn):
        if (m.from_square, m.to_square) == (a, b):
            return m

    raise AssertionError(f"{a}-{b} not legal")


def test_a_fork_is_worth_what_the_victim_cannot_save():
    game = game_from(KINGS + [(R, P.KNIGHT, "e5"),
                              (B, P.QUEEN, "c9"), (B, P.BISHOP, "f8")])

    # Blue can save the queen, or move it so that it guards the bishop:
    # the knight then takes the bishop for 5 - 3 = 2. That is what is sure.
    assert forks.fork_gain(game, R, mv(game, "e5", "d7")) == 2


def test_two_pieces_of_different_colours_are_not_a_fork():
    game = game_from(KINGS + [(R, P.KNIGHT, "e5"),
                              (B, P.QUEEN, "c9"), (Y, P.BISHOP, "f8")])

    # each owner has his own move
    assert forks.fork_gain(game, R, mv(game, "e5", "d7")) == 0


def test_a_check_plus_an_attacked_piece_is_a_fork():
    game = game_from(KINGS + [(R, P.KNIGHT, "c4"), (B, P.QUEEN, "d7")])

    # Nb6+ attacks a8 and d7: the king must move, the queen falls
    assert forks.fork_gain(game, R, mv(game, "c4", "b6")) == 9


def test_the_same_check_without_a_second_target_is_nothing():
    game = game_from(KINGS + [(R, P.KNIGHT, "c4")])

    assert forks.fork_gain(game, R, mv(game, "c4", "b6")) == 0


def test_a_reply_that_takes_the_forker_leaves_nothing():
    game = game_from(KINGS + [(R, P.KNIGHT, "e5"),
                              (B, P.QUEEN, "c9"), (B, P.BISHOP, "f8"),
                              (B, P.ROOK, "d10")])

    # the rook on d10 takes a knight on d7 down the d-file
    assert forks.fork_gain(game, R, mv(game, "e5", "d7")) == 0


def test_a_reply_that_checks_back_is_counted_as_saving_everything():
    game = game_from([
        (R, P.KING, "h1"), (R, P.KNIGHT, "e5"),      # the g-file is open
        (B, P.KING, "a8"), (B, P.QUEEN, "c9"), (B, P.BISHOP, "f8"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])

    # Qg9+ saves the queen with check: the fork is not sure
    assert forks.fork_gain(game, R, mv(game, "e5", "d7")) == 0


def test_a_fork_that_is_already_there_is_not_new():
    game = game_from(KINGS + [(R, P.KNIGHT, "d7"),
                              (B, P.QUEEN, "c9"), (B, P.BISHOP, "f8")])
    before = {B: forks.targets_now(game, R, B)}

    # the knight already forks; moving a pawn creates nothing new
    assert forks.fork_gain(game, R, mv(game, "g2", "g3"), before=before) == 0


def test_a_fork_on_a_player_who_does_not_move_next_counts_far_weight():
    # Red forks Yellow's queen and bishop; Blue moves in between
    game = game_from(KINGS + [(R, P.KNIGHT, "e5"),
                              (Y, P.QUEEN, "c9"), (Y, P.BISHOP, "f8")])
    move = mv(game, "e5", "d7")

    assert forks.fork_gain(game, R, move) == 2 * forks.FAR_WEIGHT
    assert forks.fork_gain(game, R, move, far_weight=1.0) == 2


def test_a_forker_that_a_player_in_between_can_win_does_not_count():
    # same fork on Yellow, but a Blue pawn takes the knight on d7
    game = game_from(KINGS + [(R, P.KNIGHT, "e5"), (B, P.PAWN, "c8"),
                              (Y, P.QUEEN, "c9"), (Y, P.BISHOP, "f8")])

    assert forks.fork_gain(game, R, mv(game, "e5", "d7")) == 0


def test_fork_danger_counts_the_player_just_before_me_in_full():
    # Green moves just before Red; Nk10 forks Red's two rooks
    pieces = [(R, P.KING, "h1"), (R, P.ROOK, "i9"), (R, P.ROOK, "j8"),
              (R, P.PAWN, "g2"), (R, P.PAWN, "h2"), (R, P.PAWN, "i2"),
              (R, P.ROOK, "i1"),
              (B, P.KING, "a6"), (B, P.PAWN, "a7"), (B, P.PAWN, "a5"),
              (B, P.PAWN, "b5"), (B, P.PAWN, "b6"), (B, P.PAWN, "b7"),
              (Y, P.KING, "j14"), (G, P.KING, "n10"), (G, P.PAWN, "m9"), (G, P.PAWN, "m10"), (G, P.PAWN, "m11"),
              (G, P.PAWN, "n9"), (G, P.PAWN, "n11")]
    game = game_from(pieces + [(G, P.KNIGHT, "l8")], turn=R)
    near = forks.fork_danger(game, R)
    game = game_from(pieces + [(B, P.KNIGHT, "l8")], turn=R)
    far = forks.fork_danger(game, R)

    assert near == 2
    assert far == 2 * forks.FAR_WEIGHT


def test_the_board_is_left_as_it_was():
    game = game_from(KINGS + [(R, P.KNIGHT, "e5"),
                              (B, P.QUEEN, "c9"), (B, P.BISHOP, "f8")])
    before = (game.board.hash, len(game.history), game.turn)
    forks.fork_gain(game, R, mv(game, "e5", "d7"))
    forks.fork_danger(game, R)

    assert (game.board.hash, len(game.history), game.turn) == before


def test_the_fork_token_is_off_by_default_and_parsed():
    from foursight.botspecs import make_factory

    assert make_factory("placement:auto:tm2")(1).fork is False

    bot = make_factory("placement:auto:tm2:fork:forkfar0.3")(1)

    assert bot.fork is True and bot.fork_far == 0.3


def test_a_player_with_fork_does_not_walk_into_a_sure_fork():
    from foursight.arena import SearchPlayer

    pieces = [(R, P.KING, "h1"), (R, P.ROOK, "i9"), (R, P.ROOK, "j8"),
              (R, P.PAWN, "g2"), (R, P.PAWN, "h2"), (R, P.PAWN, "i2"),
              (R, P.ROOK, "i1"),
              (B, P.KING, "a6"), (B, P.PAWN, "a7"), (B, P.PAWN, "a5"),
              (B, P.PAWN, "b5"), (B, P.PAWN, "b6"), (B, P.PAWN, "b7"),
              (Y, P.KING, "j14"), (G, P.KING, "n10"), (G, P.PAWN, "m9"),
              (G, P.PAWN, "m10"), (G, P.PAWN, "m11"), (G, P.PAWN, "n9"),
              (G, P.PAWN, "n11"), (G, P.KNIGHT, "l8")]
    game = game_from(pieces, turn=R)

    # the position as it stands lets Green fork the two rooks with Nk10
    assert forks.fork_danger(game, R) == 2

    player = SearchPlayer(1, 0, evaluator="placement", fork=True)
    moves = generate_all_legal_moves(game, R)
    scores = player._fork_adjust(game, moves, [0.0] * len(moves))
    best = max(scores)
    chosen = moves[scores.index(best)]
    game.make_move(chosen)

    assert forks.fork_danger(game, R) == 0


def test_the_best_first_shortcut_gives_the_same_best_move_as_the_full_sum():
    import random
    from foursight.arena import SearchPlayer

    pieces = [(R, P.KING, "h1"), (R, P.ROOK, "i9"), (R, P.ROOK, "j8"),
              (R, P.PAWN, "g2"), (R, P.PAWN, "h2"), (R, P.PAWN, "i2"),
              (R, P.ROOK, "i1"),
              (B, P.KING, "a6"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
              (G, P.PAWN, "m9"), (G, P.PAWN, "m10"), (G, P.PAWN, "m11"),
              (G, P.PAWN, "n9"), (G, P.PAWN, "n11"), (G, P.KNIGHT, "l8")]
    rng = random.Random(3)

    for _ in range(5):
        game = game_from(pieces, turn=R)
        moves = generate_all_legal_moves(game, R)
        scores = [rng.random() * 0.3 for _ in moves]
        player = SearchPlayer(1, 0, evaluator="placement", fork=True)
        lazy = player._fork_adjust(game, moves, scores)
        full = []

        for move, score in zip(moves, scores):
            gain = forks.fork_gain(game, R, move, player.fork_far, {
                v: forks.targets_now(game, R, v) for v in (B, Y, G)})
            game.make_move(move)
            danger = forks.fork_danger(game, R, player.fork_far)
            game.undo_move()
            full.append(score + player.SAVE_WEIGHT * (
                player.fork_off * gain - player.fork_def * danger))

        assert abs(max(lazy) - max(full)) < 1e-12
        assert lazy.index(max(lazy)) == full.index(max(full))


def test_a_fork_bonus_never_lifts_a_move_above_a_checkmate_the_search_preferred():
    from foursight.arena import SearchPlayer

    # Rh8 mates Green's king on n8 (boxed in by its own pawns); Ne5-d7 also
    # forks Blue's queen and bishop
    pieces = [
        (R, P.KING, "h1"), (R, P.PAWN, "g2"), (R, P.PAWN, "h2"),
        (R, P.PAWN, "i2"), (R, P.ROOK, "i1"),
        (R, P.ROOK, "h5"), (R, P.KNIGHT, "e5"),
        (B, P.KING, "a6"), (B, P.PAWN, "a7"), (B, P.PAWN, "a5"),
        (B, P.PAWN, "b5"), (B, P.PAWN, "b6"), (B, P.PAWN, "b7"),
        (B, P.QUEEN, "c9"), (B, P.BISHOP, "f8"),
        (Y, P.KING, "j14"),
        (G, P.KING, "n8"), (G, P.PAWN, "n7"), (G, P.PAWN, "n9"),
        (G, P.PAWN, "m7"), (G, P.PAWN, "m9")]
    game = game_from(pieces)
    moves = generate_all_legal_moves(game, R)
    mate = next(m for m in moves if (m.from_square, m.to_square) == ("h5", "h8"))
    fork = next(m for m in moves if (m.from_square, m.to_square) == ("e5", "d7"))

    assert forks.fork_gain(game, R, fork) > 0
    scores = [-1.0] * len(moves)
    scores[moves.index(mate)] = 0.0
    scores[moves.index(fork)] = -0.05      # the bonus alone would lift it past 0
    player = SearchPlayer(1, 0, evaluator="placement", fork=True)
    adjusted = player._fork_adjust(game, moves, scores)

    assert adjusted[moves.index(mate)] == 0.0
    assert max(adjusted) == adjusted[moves.index(mate)]
    assert adjusted[moves.index(fork)] > scores[moves.index(fork)]
