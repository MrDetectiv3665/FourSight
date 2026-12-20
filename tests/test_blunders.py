"""
Tests for pruning obvious blunders (foursight.blunders) and attackers_of.

Run from the project root:  python -m pytest tests/test_blunders.py -v
"""

from foursight.arena import SearchPlayer
from foursight.blunders import exchange_loss, is_obvious_blunder
from foursight.pieces import Color, PieceType
from foursight.rules import attackers_of, generate_all_legal_moves
from foursight.search import play_and_search, search
from tests.test_quiescence import game_from, match_from

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
P = PieceType


def find(game, a, b):
    for m in generate_all_legal_moves(game, game.turn):
        if (m.from_square, m.to_square) == (a, b):
            return m

    raise AssertionError(f"{a}-{b} not legal")


def judged(game, a, b):
    """is_obvious_blunder for the move a-b, which it makes and undoes."""
    game.prune_min_loss = 2
    move = find(game, a, b)
    game.make_move(move)

    try:
        return is_obvious_blunder(game, move)
    finally:
        game.undo_move()


# A red knight on e4 may step to d6 (a blue pawn on c7 takes it) or
# stay safe.
HANGING = [
    (R, P.KING, "g1"), (R, P.KNIGHT, "e4"),
    (B, P.KING, "a8"), (B, P.PAWN, "c7"),
    (Y, P.KING, "j14"), (G, P.KING, "n10"),
]


def test_attackers_of_counts_defenders_of_own_pieces_too():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e4"), (R, P.ROOK, "e1"),
        (B, P.KING, "a8"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])

    types = [p.type for p in attackers_of(game.board, "e4", R)]

    assert types == [P.ROOK]


def test_attackers_of_ignores_dead_pieces():
    game = game_from([
        (R, P.KING, "g1"), (B, P.KING, "a8"), (B, P.ROOK, "e8"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    game.board.piece_at("e8").zombie = True

    assert attackers_of(game.board, "e4", B) == []


def test_an_undefended_knight_attacked_by_a_pawn_is_lost_in_full():
    game = game_from(HANGING)
    game.make_move(find(game, "e4", "d6"))

    knight = game.board.piece_at("d6")

    assert exchange_loss(game, "d6", knight, R) == 3
    game.undo_move()


def test_a_defended_knight_loses_only_the_difference():
    game = game_from(HANGING + [(R, P.PAWN, "c5")])   # c5 guards d6
    game.make_move(find(game, "e4", "d6"))
    knight = game.board.piece_at("d6")

    assert exchange_loss(game, "d6", knight, R) == 3 - 1
    game.undo_move()


def test_a_check_is_compensation():
    # Ng5+ is taken by the pawn on f4 for nothing... but it checks f7.
    placements = [
        (R, P.KING, "g1"), (R, P.KNIGHT, "e4"),
        (B, P.PAWN, "f4"), (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ]
    checking = game_from(placements + [(B, P.KING, "f7")])
    quiet = game_from(placements + [(B, P.KING, "a8")])

    assert judged(quiet, "e4", "g5") is True
    assert judged(checking, "e4", "g5") is False


def test_attacking_a_piece_worth_the_loss_is_compensation():
    game = game_from(HANGING + [(Y, P.ROOK, "f7")])

    # Nd6 is taken by the c7 pawn (blue) but attacks yellow's rook on f7,
    # which blue's capture does not save.
    assert judged(game, "e4", "d6") is False


def test_a_piece_with_a_safe_flight_may_not_run_to_another_bad_square():
    placements = [
        (R, P.KING, "g1"), (R, P.KNIGHT, "d6"),
        (B, P.KING, "a8"), (B, P.PAWN, "c7"), (B, P.PAWN, "e4"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ]
    game = game_from(placements)

    # d6 is attacked by the c7 pawn and f5 by the e4 pawn, but f7 is safe:
    # running to f5 gives the knight away (Qe4xj4 instead of Qe4-a8).
    assert judged(game, "d6", "f5") is True
    assert judged(game, "d6", "f7") is False


def test_a_trapped_piece_may_run_to_another_bad_square():
    # d1 is attacked by the h5 bishop; both flights, e3 (d4 pawn) and f2
    # (e1 pawn), are attacked too: nothing new is lost by going to either.
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "d1"),
        (B, P.KING, "a8"), (B, P.BISHOP, "h5"),
        (B, P.PAWN, "d4"), (B, P.PAWN, "e1"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])

    assert judged(game, "d1", "e3") is False
    assert judged(game, "d1", "f2") is False


def test_a_capture_that_pays_for_the_piece_is_not_a_blunder():
    game = game_from(HANGING + [(B, P.ROOK, "d6")])

    # Nxd6 wins a rook (5) and loses the knight (3).
    assert judged(game, "e4", "d6") is False


def test_never_prunes_when_every_move_is_a_blunder_search_still_answers():
    game = game_from(HANGING)
    game.prune_blunders = True
    game.evaluator = "placement"

    value = search(game, 2)

    assert value is not None


def test_pruned_moves_are_counted_and_not_searched():
    game = game_from(HANGING)
    move = find(game, "e4", "d6")

    assert play_and_search(game, move, 1, prune=False) is not None

    game.prune_blunders = True
    assert play_and_search(game, move, 1, prune=True) is None
    assert game.search_stats.pruned == 1


def test_player_with_pruning_never_steps_into_the_capture():
    match = match_from(HANGING)

    for seed in range(4):
        player = SearchPlayer(1, seed, evaluator="placement", qdepth=0,
                              prune=True)
        move = player.choose(match, None).action

        assert (move.from_square, move.to_square) != ("e4", "d6")


def test_attacking_only_a_pawn_does_not_make_up_for_a_knight():
    game = game_from(HANGING + [(B, P.PAWN, "f7")])

    assert judged(game, "e4", "d6") is True


def test_nothing_is_pruned_while_in_check():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e2"),
        (B, P.KING, "a8"), (B, P.ROOK, "g8"), (B, P.PAWN, "f4"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    game.prune_blunders = True
    game.evaluator = "placement"

    assert any((m.from_square, m.to_square) == ("e2", "g3")
               for m in generate_all_legal_moves(game, R))   # the block exists

    search(game, 1)

    assert game.search_stats.pruned == 0


def test_queen_for_a_defended_pawn_with_check_is_a_blunder():
    game = game_from([
        (R, P.KING, "g1"), (R, P.QUEEN, "h4"),
        (B, P.KING, "a8"), (B, P.PAWN, "h8"), (B, P.ROOK, "j8"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])

    assert judged(game, "h4", "h8")


def test_a_cheap_piece_for_a_check_is_still_excused():
    game = game_from([
        (R, P.KING, "g1"), (R, P.KNIGHT, "e4"),
        (B, P.KING, "d8"), (B, P.PAWN, "c7"),
        (Y, P.KING, "j14"), (G, P.KING, "n10"),
    ])
    game.prune_min_loss = 2
    move = find(game, "e4", "f6")           # a knight check on d8? (if legal)
    game.make_move(move)
    try:
        assert not is_obvious_blunder(game, move)
    finally:
        game.undo_move()


def test_a_threat_does_not_excuse_when_the_threatened_side_just_takes():
    # Real game: Bf1xb5 takes a pawn, attacks a rook on a4, but the bishop
    # on a6 (same player) simply takes it.
    from foursight.replay import replay, parse_move

    match = replay(
        "1. Ne1-f3 .. b9-d9 .. Ne14-f12 .. Nn10-l11\n"
        "2. e2-e4 .. Qa8xf13+ .. Kg14xQf13 .. Nn5-l4"
    )
    game = match.game
    game.prune_min_loss = 2
    move = parse_move(match, "Bf1xb5")
    game.make_move(move)

    try:
        assert is_obvious_blunder(game, move)
    finally:
        game.undo_move()


ARENA11_BEFORE_YELLOW_18 = """\
1. Ne1-f3 .. Na10-c11 .. e13-e12 .. Nn10-l11
2. Nj1-k3 .. Na5-c6 .. e12-e11 .. m4-l4
3. Nk3-j1 .. Ra4-a5 .. Ne14-d12 .. Nn5-l6
4. d2-d4 .. b4-c4 .. e11-e10 .. Rn4-n5
5. Rd1-d2 .. b8-c8 .. Nd12-f11 .. m10-l10
6. e2-e3 .. Nc11xe10 .. g13-g12+ .. m9-k9
7. Bf1-e2 .. b9-c9 .. Rd14-e14 .. Nl11-m9
8. Nj1-i3 .. b11-d11 .. Re14-e13 .. Bn9-l11
9. Ni3-g4 .. Ba9-c7 .. d13-d12 .. Bl11-k10
10. Rk1-j1 .. Qa8-a9 .. Nf11-h10 .. Bk10-l9
11. Ng4-f6 .. Ne10xd12 .. Nh10-f11 .. Bl9-k10
12. Qg1-e1 .. Nd12-b11 .. Qh14-e11 .. Bk10-l9
13. Kh1-g1 .. Bc7xi13 .. Qe11xd11 .. Bl9-k10
14. Qe1-d1 .. Bi13-c7 .. Qd11-d14 .. Bk10-l9
15. Kg1-h1 .. Bc7-b8 .. Qd14-e14 .. Bl9-k10
16. Qd1-f1 .. Bb8-c7 .. Re13-e10 .. Bk10-l9
17. Qf1-g1 .. Bc7-b8 .. Re10xb10 .. Bl9-j7
18. Qg1-f1 .. Bb8-c7
"""


def test_rook_takes_knight_and_uncovers_an_attack_on_the_queen_is_not_pruned():
    # arena 11, yellow's move 18: Rb10xb11 gives up a rook for a knight on
    # its own square, but uncovers an attack on blue's queen. It was
    # pruned as an obvious blunder; with the discovered attack in mind it
    # is only searched, and a depth-3 search rates it the best move.
    from foursight.replay import replay
    from foursight.rules import generate_all_legal_moves
    from foursight.blunders import is_obvious_blunder

    match = replay(ARENA11_BEFORE_YELLOW_18)
    game = match.game
    move = next(m for m in generate_all_legal_moves(game, game.turn)
                if (m.from_square, m.to_square) == ("b10", "b11"))

    game.make_move(move)
    try:
        assert not is_obvious_blunder(game, move)
    finally:
        game.undo_move()


def test_a_move_that_checkmates_is_not_a_blunder_even_if_it_hangs_the_piece():
    from foursight.blunders import is_obvious_blunder, gives_checkmate
    from foursight.arena import SearchPlayer
    from foursight.replay import replay

    lines = """1. f2-f3 .. b7-c7 .. g13-g12 .. m6-l6
2. Qg1-f2 .. Ba6-c8 .. i13-i12 .. Nn10-l11
3. k2-k4 .. b4-d4 .. Qh14xm9+ .. Nl11xQm9
4. Qf2xNm9+ .. Bc8xg12""".split("\n")
    match = replay("\n".join(lines))
    move = next(m for m in match.legal_moves()
                if (m.from_square, m.to_square) == ("f14", "l8"))
    game = match.game
    game.make_move(move)

    assert gives_checkmate(game, move.piece.color)
    assert not is_obvious_blunder(game, move)
    game.undo_move()
