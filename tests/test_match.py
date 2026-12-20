"""
Tests for foursight.match: points, elimination, game end.

Run from the project root:  python -m pytest tests/test_match.py -v

Positions are small hand-built boards. Each mate / stalemate / check
position asserts its own preconditions (who is in check, who has legal
moves) so a mistake in the geometry fails loudly instead of passing.
"""

import pytest

from foursight.game import Game
from foursight.match import Match, compute_placements, move_key
from foursight.movegen import generate_moves
from foursight.pieces import Color, Piece, PieceType
from foursight.rules import generate_all_legal_moves, is_in_check
from foursight.scoring import ScoringRules
from foursight.zobrist import compute_hash

R, B, Y, G = Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN
ALL = (R, B, Y, G)
P = PieceType


def quiet_rules(**changes):
    """Rules with every draw condition off unless a test turns it on."""
    settings = dict(
        insufficient_material_draw=False,
        no_progress_draw_moves=0,
        repetition_draw=0,
    )
    settings.update(changes)
    return ScoringRules(**settings)


def game_from(placements, turn=R, active=ALL):
    """placements: (color, type, square) or (color, type, square, dead)."""
    game = Game()

    for i, spec in enumerate(placements):
        color, ptype, square = spec[:3]
        dead = len(spec) > 3 and spec[3]
        game.board.add_piece(
            Piece(id=f"p{i}", color=color, type=ptype, square=square,
                  zombie=dead)
        )

    game.turn = turn
    game.active_players = list(active)
    game.board.hash = compute_hash(game)
    return game


def play_key(match, from_square, to_square):
    for move in match.legal_moves():
        if (move.from_square, move.to_square) == (from_square, to_square):
            match.play(move)
            return
    raise AssertionError(f"{from_square}-{to_square} is not legal")


# Four kings far from everything else used below.
KINGS = [
    (R, P.KING, "e4"),
    (B, P.KING, "c9"),
    (Y, P.KING, "j10"),
    (G, P.KING, "k6"),
]


# ---------------------------------------------------------------
# Placements
# ---------------------------------------------------------------

def test_placements_without_ties():
    placements, ranking = compute_placements({R: 10, B: 30, Y: 20, G: 0})

    assert placements == {B: 1.0, Y: 2.0, R: 3.0, G: 4.0}
    assert ranking == [[B], [Y], [R], [G]]


def test_tied_players_share_the_average_place():
    placements, ranking = compute_placements({R: 5, B: 5, Y: 3, G: 0})

    assert placements[R] == placements[B] == 1.5
    assert placements[Y] == 3.0
    assert placements[G] == 4.0
    assert sorted(ranking[0], key=lambda c: c.value) == [R, B]


def test_everyone_tied_gets_two_and_a_half():
    placements, _ = compute_placements({R: 0, B: 0, Y: 0, G: 0})

    assert set(placements.values()) == {2.5}


# ---------------------------------------------------------------
# Capture points
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    "victim, expected",
    [
        (P.PAWN, 1),
        (P.KNIGHT, 3),
        (P.BISHOP, 5),
        (P.ROOK, 5),
        (P.QUEEN, 9),
        (P.DENOTED_QUEEN, 1),     # promoted queen: 1 point
    ],
)
def test_capture_points_by_piece(victim, expected):
    game = game_from(KINGS + [
        (R, P.ROOK, "d5"),
        (B, victim, "g5"),
    ])
    match = Match(game, quiet_rules())

    play_key(match, "d5", "g5")

    assert match.points[R] == expected
    assert match.points[B] == match.points[Y] == match.points[G] == 0


def test_capturing_a_dead_piece_is_worth_nothing():
    game = game_from(
        [
            (R, P.KING, "e4"),
            (Y, P.KING, "j10"),
            (G, P.KING, "k6"),
            (R, P.ROOK, "d5"),
            (B, P.QUEEN, "g5", True),      # eliminated player's queen
        ],
        active=(R, Y, G),
    )
    match = Match(game, quiet_rules())

    play_key(match, "d5", "g5")

    assert match.points[R] == 0
    assert game.board.piece_at("g5").color == R


def test_capture_is_recorded_as_an_event():
    game = game_from(KINGS + [(R, P.ROOK, "d5"), (B, P.KNIGHT, "g5")])
    match = Match(game, quiet_rules())

    play_key(match, "d5", "g5")

    captures = [e for e in match.events if e.kind == "capture"]

    assert len(captures) == 1
    assert captures[0].player == R and captures[0].points == 3


# ---------------------------------------------------------------
# Checkmate and stalemate
# ---------------------------------------------------------------

MATE_POSITION = [
    (B, P.KING, "a8"),
    (R, P.QUEEN, "c8"),     # checks along rank 8, covers b7 b8 b9
    (R, P.ROOK, "a4"),      # covers a7
    (R, P.ROOK, "a11"),     # covers a9
    (R, P.KING, "e4"),
    (Y, P.KING, "j12"),
    (G, P.KING, "k6"),
]

STALEMATE_POSITION = [
    (B, P.KING, "a8"),
    (R, P.QUEEN, "c7"),     # covers a7 b7 b8 a9
    (R, P.ROOK, "b11"),     # covers b9
    (R, P.KING, "e4"),
    (Y, P.KING, "j12"),
    (G, P.KING, "k6"),
]


def test_checkmate_gives_the_checking_player_20_and_eliminates():
    game = game_from(MATE_POSITION, turn=B)

    # Preconditions, using the engine's own rules.
    assert is_in_check(game.board, B)
    assert generate_all_legal_moves(game, B) == []
    for other in (R, Y, G):
        assert not is_in_check(game.board, other)
        assert generate_all_legal_moves(game, other)

    match = Match(game, quiet_rules())

    assert match.points[R] == 20
    assert match.eliminated[B] == "checkmate"
    assert match.active == [R, Y, G]
    assert match.turn == Y                      # play moved on
    assert not match.over
    assert all(p.zombie for p in game.board.pieces_of_color(B))
    assert not any(p.zombie for p in game.board.pieces_of_color(R))


def test_stalemate_gives_the_stalemated_player_20_and_eliminates():
    game = game_from(STALEMATE_POSITION, turn=B)

    assert not is_in_check(game.board, B)
    assert generate_all_legal_moves(game, B) == []

    match = Match(game, quiet_rules())

    assert match.points[B] == 20
    assert match.points[R] == match.points[Y] == match.points[G] == 0
    assert match.eliminated[B] == "stalemate"
    assert match.turn == Y


def test_stalemate_points_follow_the_rules_setting():
    game = game_from(STALEMATE_POSITION, turn=B)

    match = Match(game, quiet_rules(stalemate_points=7))

    assert match.points[B] == 7


# Green king n8 mated by: queen on rank 8 (check, covers m8), rook on
# rank 7 (covers m7 n7). A rook on rank 9 covers m9 n9.
MATE_NET = [
    (G, P.KING, "n8"),
    (R, P.ROOK, "d7"),
    (R, P.KING, "e4"),
    (B, P.KING, "a11"),
    (Y, P.KING, "j13"),
]


def test_mate_credit_stays_with_the_player_who_made_the_mate():
    # Red's queen move makes it checkmate for green. Blue then checks
    # the green king as well (a later, more recent check) and yellow
    # moves; when green's turn comes red still gets the points.
    game = game_from(
        MATE_NET + [
            (R, P.ROOK, "d9"),
            (R, P.QUEEN, "h5"),
            (B, P.BISHOP, "h4"),
        ]
    )

    for color in ALL:
        assert not is_in_check(game.board, color)

    match = Match(game, quiet_rules())

    play_key(match, "h5", "h8")             # red: check and mate
    assert is_in_check(game.board, G)
    assert generate_all_legal_moves(game, G) == []

    play_key(match, "h4", "i3")             # blue also checks green
    assert is_in_check(game.board, G)

    play_key(match, "j13", "j12")           # yellow: irrelevant

    assert match.eliminated[G] == "checkmate"
    assert match.points[R] == 20
    assert match.points[B] == match.points[Y] == 0


def test_mate_credit_goes_to_a_quiet_move_that_makes_the_mate():
    # Red checks the green king, but m9/n9 are still free. Blue's QUIET
    # rook move then covers them: that move made it checkmate.
    game = game_from(
        MATE_NET + [
            (R, P.QUEEN, "h5"),
            (B, P.ROOK, "d10"),
        ]
    )
    match = Match(game, quiet_rules())

    play_key(match, "h5", "h8")             # red: check, not yet mate
    assert is_in_check(game.board, G)
    assert generate_all_legal_moves(game, G)

    play_key(match, "d10", "d9")            # blue: quiet, makes it mate
    assert not is_in_check(game.board, B)
    assert generate_all_legal_moves(game, G) == []

    play_key(match, "j13", "j12")

    assert match.eliminated[G] == "checkmate"
    assert match.points[B] == 20
    assert match.points[R] == 0


def test_mate_credit_is_lost_when_the_mate_is_broken_and_made_again():
    match = Match(game_from(MATE_NET + [(R, P.QUEEN, "h8")]), quiet_rules())

    match._mate_cause[G] = R
    match._mate_cause.pop(G)               # mate broken
    match._mate_cause.setdefault(G, B)     # made again by blue

    assert match._mate_cause[G] == B


def test_mate_credit_fallback_for_a_position_that_starts_as_mate():
    # No move on record: first attacker after the mated player.
    game = game_from(MATE_POSITION, turn=B)
    match = Match(game, quiet_rules())

    assert match.points[R] == 20


def test_dead_pieces_do_not_give_check():
    game = game_from(
        [
            (R, P.KING, "e4"),
            (R, P.ROOK, "h2"),
            (B, P.ROOK, "e9", True),         # dead rook on red's file
            (Y, P.KING, "j10"),
            (G, P.KING, "k6"),
        ],
        active=(R, Y, G),
    )
    match = Match(game, quiet_rules())

    assert not is_in_check(game.board, R)
    assert match.eliminated[B] == "not_playing"
    assert len(match.legal_moves()) > 0


# ---------------------------------------------------------------
# Simultaneous checks
# ---------------------------------------------------------------

def check_position(mover_type, green_king):
    return [
        (R, mover_type, "f4"),
        (R, P.KING, "e4"),
        (B, P.KING, "a8"),
        (Y, P.KING, "k8"),
        (G, P.KING, green_king),
    ]


@pytest.mark.parametrize(
    "mover, green_king, expected",
    [
        (P.ROOK, "k6", 1),             # two kings, non-queen
        (P.QUEEN, "k6", 1),            # two kings, queen
        (P.DENOTED_QUEEN, "k6", 1),    # promoted queen counts as a queen
        (P.ROOK, "f12", 5),            # three kings, non-queen
        (P.QUEEN, "f12", 5),           # three kings, queen
        (P.DENOTED_QUEEN, "f12", 5),
    ],
)
def test_checking_several_kings_at_once(mover, green_king, expected):
    game = game_from(check_position(mover, green_king))

    # Two-king cases: nobody is in check before the move. (In the
    # three-king cases the green king on the f-file is already attacked
    # by the rook from f4; the bonus counts kings attacked afterwards.)
    if green_king == "k6":
        for color in ALL:
            assert not is_in_check(game.board, color)

    match = Match(game, quiet_rules())
    play_key(match, "f4", "f8")

    assert is_in_check(game.board, B) and is_in_check(game.board, Y)
    assert is_in_check(game.board, G) == (green_king == "f12")
    assert match.points[R] == expected
    assert [e.kind for e in match.events] == ["multi_check"]


def test_single_check_scores_nothing():
    game = game_from([
        (R, P.ROOK, "f4"),
        (R, P.KING, "e4"),
        (B, P.KING, "a8"),
        (Y, P.KING, "j10"),
        (G, P.KING, "k6"),
    ])
    match = Match(game, quiet_rules())

    play_key(match, "f4", "f8")

    assert is_in_check(game.board, B)
    assert match.points[R] == 0


# ---------------------------------------------------------------
# Resigning, running out of time, last player standing
# ---------------------------------------------------------------

def test_resign_removes_the_player_and_makes_their_pieces_dead():
    match = Match()

    match.resign(B)

    assert match.active == [R, Y, G]
    assert match.eliminated[B] == "resign"
    assert all(p.zombie for p in match.game.board.pieces_of_color(B))
    assert not match.over


def test_resigning_on_your_turn_passes_the_turn():
    match = Match()
    assert match.turn == R

    match.resign(R)

    assert match.turn == B


def test_turn_order_skips_eliminated_players():
    match = Match()
    match.resign(Y)

    seen = []
    for _ in range(6):
        seen.append(match.turn)
        match.play(match.legal_moves()[0])

    assert seen == [R, B, G, R, B, G]


def test_last_player_standing_gets_20_per_live_king():
    match = Match()

    match.resign(B)
    match.resign(Y)
    assert not match.over

    match.flag(G)

    assert match.over
    assert match.result.reason == "last_standing"
    assert match.points[R] == 60            # three live kings
    assert match.result.placements[R] == 1.0
    assert match.result.placements[B] == 3.0    # three-way tie for 2nd


def test_mated_players_kings_do_not_count_as_live():
    match = Match()
    match._eliminate(B, "checkmate")
    match._eliminate(Y, "stalemate")
    match.resign(G)

    assert match.over
    assert match.points[R] == 20            # only the resigner's king


def test_resigning_twice_or_after_the_end_is_an_error():
    match = Match()
    match.resign(B)

    with pytest.raises(ValueError):
        match.resign(B)

    match.resign(Y)
    match.resign(G)

    with pytest.raises(ValueError):
        match.resign(R)
    with pytest.raises(ValueError):
        match.play(generate_moves(match.game.board,
                                  match.game.board.piece_at("d2"))[0])


# ---------------------------------------------------------------
# Claiming the win
# ---------------------------------------------------------------

def two_left_match(red_points, other_points=None):
    match = Match()
    match._eliminate(Y, "checkmate")
    match._eliminate(G, "checkmate")
    match.points = {R: red_points, B: 0, Y: 3, G: 2}
    if other_points:
        match.points.update(other_points)
    return match


def test_cannot_claim_with_a_lead_of_20():
    match = two_left_match(23)              # 23 - 3 = 20

    assert not match.can_claim_win(R)

    with pytest.raises(ValueError):
        match.claim_win(R)


def test_can_claim_with_a_lead_of_21():
    match = two_left_match(24)              # 24 - 3 = 21

    assert match.can_claim_win(R)
    assert not match.can_claim_win(B)       # blue is not ahead


def test_claim_win_ends_the_game_and_gives_the_other_player_20():
    match = two_left_match(25)

    match.claim_win(R)

    assert match.over
    assert match.result.reason == "claim_win"
    assert match.points[B] == 20            # the claimer's live king
    assert match.points[R] == 25
    assert match.result.placements[R] == 1.0


def test_lead_is_measured_against_eliminated_players_too():
    # Red leads blue by 25 but yellow (eliminated) is only 20 behind.
    match = two_left_match(25, {Y: 5})

    assert not match.can_claim_win(R)


def test_cannot_claim_with_three_players_left():
    match = Match()
    match._eliminate(Y, "checkmate")
    match.points[R] = 50

    assert not match.can_claim_win(R)


def test_eliminated_player_cannot_claim():
    match = two_left_match(25)

    assert not match.can_claim_win(Y)


# ---------------------------------------------------------------
# Draws
# ---------------------------------------------------------------

def quiet_move(match):
    """First legal non-pawn, non-capturing move (deterministic)."""
    moves = sorted(match.legal_moves(), key=move_key)

    for move in moves:
        if move.piece.type is not P.PAWN and move.captured_piece is None:
            return move

    raise AssertionError("no quiet move")


def test_no_progress_draw_gives_each_active_player_10():
    # Counted in the starting color's turns: red's 2nd move ends it.
    match = Match(rules=quiet_rules(no_progress_draw_moves=2))

    for _ in range(4):
        match.play(quiet_move(match))
        assert not match.over

    match.play(quiet_move(match))

    assert match.over
    assert match.ply == 5
    assert match.result.reason == "no_progress"
    assert [match.points[c] for c in ALL] == [10, 10, 10, 10]


def test_pawn_move_resets_the_no_progress_count():
    match = Match(rules=quiet_rules(no_progress_draw_moves=3))

    for _ in range(8):                  # two rounds of quiet moves
        match.play(quiet_move(match))

    assert match.turn == R
    pawn_move = next(
        m for m in match.legal_moves() if m.piece.type is P.PAWN
    )
    match.play(pawn_move)               # red's third turn: but a pawn move

    for _ in range(8):
        match.play(quiet_move(match))

    assert not match.over               # red has had only two turns since


def test_no_progress_count_follows_a_color_that_is_out():
    # Blue made the last capture/pawn move and is then checkmated. The
    # draw still comes on blue's 3rd turn slot after it: right after
    # red's move, with blue skipped.
    match = Match(rules=quiet_rules(no_progress_draw_moves=3))
    match._anchor = B
    match._eliminate(B, "checkmate")

    expected_end = 7                    # red moves at plies 1, 4, 7

    while not match.over:
        match.play(quiet_move(match))

    assert match.ply == expected_end
    assert match.result.reason == "no_progress"
    assert match.points[B] == 0 and match.points[R] == 10


def test_threefold_repetition_is_a_draw():
    match = Match(rules=quiet_rules(repetition_draw=3))

    cycle = [
        ("e1", "d3"), ("a5", "c4"), ("e14", "d12"), ("n5", "l4"),
        ("d3", "e1"), ("c4", "a5"), ("d12", "e14"), ("l4", "n5"),
    ]

    for ply, (a, b) in enumerate(cycle * 2, start=1):
        assert not match.over, f"ended early at ply {ply}"
        play_key(match, a, b)

    assert match.over
    assert match.result.reason == "repetition"
    assert match.ply == 16
    assert [match.points[c] for c in ALL] == [10, 10, 10, 10]


def test_only_kings_left_is_a_draw():
    game = game_from(KINGS)

    match = Match(game, ScoringRules())

    assert match.over
    assert match.result.reason == "insufficient_material"
    # 20 points for each king but the last, shared by four players
    assert [match.points[c] for c in ALL] == [15, 15, 15, 15]


def test_draw_points_go_only_to_players_still_in_the_game():
    game = game_from(KINGS)
    game.active_players = [R, Y, G]

    match = Match(game, ScoringRules())

    assert match.over
    assert match.points[B] == 0
    # 40 points shared by three players (not a whole number: rounded)
    assert [match.points[c] for c in (R, Y, G)] == [13, 13, 13]


# ---------------------------------------------------------------
# Move validation
# ---------------------------------------------------------------

def test_illegal_move_is_rejected_and_changes_nothing():
    match = Match()
    # A black... a Blue piece's move while it is Red's turn.
    blue_move = generate_moves(
        match.game.board, match.game.board.piece_at("a5")
    )[0]

    with pytest.raises(ValueError):
        match.play(blue_move)

    assert match.turn == R and match.ply == 0


def test_moves_that_leave_the_king_in_check_are_not_offered():
    # Red knight pinned to its king by a blue rook.
    game = game_from([
        (R, P.KING, "d5"),
        (R, P.KNIGHT, "f5"),
        (B, P.ROOK, "k5"),
        (B, P.KING, "c9"),
        (Y, P.KING, "j10"),
        (G, P.KING, "k7"),
    ])
    match = Match(game, quiet_rules())

    assert all(m.piece.type is P.KING for m in match.legal_moves())


def test_player_who_never_played_leaves_no_live_king_bonus():
    game = game_from(KINGS, active=(R, Y, G))     # blue king on the board
    match = Match(game, quiet_rules())

    match.resign(Y)
    match.resign(G)

    assert match.over
    assert match.points[R] == 40            # yellow + green kings only


# ---------------------------------------------------------------
# Insufficient material depends on how many players are left
# ---------------------------------------------------------------

def test_a_knight_keeps_a_four_player_game_going():
    game = game_from(KINGS + [(R, P.KNIGHT, "g5")])

    assert not Match(game, ScoringRules()).over


def test_a_knight_keeps_a_three_player_game_going():
    game = game_from(KINGS + [(R, P.KNIGHT, "g5")], active=(R, Y, G))

    assert not Match(game, ScoringRules()).over


@pytest.mark.parametrize(
    "extra, drawn",
    [
        ([(R, P.KNIGHT, "g5")], True),
        ([(R, P.KNIGHT, "g5"), (G, P.KNIGHT, "g8")], True),
        ([(R, P.BISHOP, "g5")], True),
        ([(R, P.KNIGHT, "g5"), (R, P.KNIGHT, "g8"),
          (G, P.KNIGHT, "g9")], False),
        ([(R, P.BISHOP, "g5"), (G, P.BISHOP, "g9")], False),
        ([(R, P.BISHOP, "g5"), (R, P.KNIGHT, "g8")], False),
        ([(R, P.ROOK, "g5")], False),
        ([(R, P.PAWN, "g5")], False),
        ([(R, P.DENOTED_QUEEN, "g5")], False),
    ],
)
def test_two_player_insufficient_material(extra, drawn):
    game = game_from(KINGS[:1] + KINGS[3:] + extra, active=(R, G))

    assert Match(game, ScoringRules()).over == drawn


def test_pieces_of_players_who_are_out_do_not_keep_the_game_alive():
    game = game_from(
        KINGS[:1] + KINGS[2:] + [(B, P.QUEEN, "g5", True)],   # dead queen
        active=(R, Y, G),
    )

    assert Match(game, ScoringRules()).over


def test_elimination_down_to_two_can_trigger_the_material_draw():
    game = game_from(
        [(R, P.KING, "e4"), (R, P.KNIGHT, "g5"),
         (Y, P.KING, "j10"), (G, P.KING, "k6")],
        active=(R, Y, G),
    )
    match = Match(game, ScoringRules())
    assert not match.over

    match.resign(Y)

    assert match.over
    assert match.result.reason == "insufficient_material"
    # Yellow's king still walks: three kings, 40 points for two players
    assert match.points[R] == match.points[G] == 20


# ---------------------------------------------------------------
# Dead kings walking
# ---------------------------------------------------------------

def test_resigned_players_king_keeps_taking_turns():
    match = Match(rules=quiet_rules())
    match.resign(B)

    for _ in range(6):
        match.play(match.legal_moves()[0])

    blue = [t for c, t in match.notation if c == B]

    assert blue[0] == "R"                    # the resignation itself
    assert len(blue) >= 3 and all(t.startswith("K") for t in blue[1:])
    # plies: 6 played by the others + the walking king's moves
    assert match.ply == 6 + len(blue) - 1


def walking_position():
    return game_from(
        [
            (R, P.KING, "e4"), (R, P.ROOK, "h2"),
            (B, P.KING, "d8"),
            (Y, P.KING, "j13"),
            (G, P.KING, "k6"),
        ],
        turn=R,
    )


def test_walking_king_moves_are_legal_and_deterministic_with_a_seed():
    def run(seed):
        match = Match(walking_position(), quiet_rules(), seed=seed)
        match.resign(B)
        moves = []

        for _ in range(6):
            match.play(sorted(match.legal_moves(), key=move_key)[0])

        return [t for c, t in match.notation if c == B]

    assert run(1) == run(1)
    assert any(t.startswith("K") for t in run(1))


def test_walking_king_never_moves_into_attack():
    match = Match(walking_position(), quiet_rules())
    match.resign(B)

    moves = match._walking_moves(B)

    assert moves
    board = match.game.board

    for move in moves:
        match.game.make_move(move)
        assert not is_in_check(board, B)
        match.game.undo_move()


def test_walking_king_may_capture_dead_pieces_including_its_own():
    game = game_from(
        [
            (R, P.KING, "e4"), (Y, P.KING, "j13"), (G, P.KING, "k6"),
            (B, P.KING, "d8"),
            (B, P.PAWN, "d9", True),            # its own dead pawn
            (R, P.PAWN, "e8", True),            # someone else's dead pawn
        ],
        active=(R, Y, G),
    )
    match = Match(game, quiet_rules())
    match.walking.append(B)

    squares = {m.to_square for m in match._walking_moves(B)}

    assert {"d9", "e8"} <= squares


def test_walking_king_cannot_capture_a_live_piece_it_would_be_attacked_after():
    game = game_from(
        [
            (R, P.KING, "e4"), (Y, P.KING, "j13"), (G, P.KING, "k6"),
            (B, P.KING, "d8"),
            (R, P.ROOK, "e9"),                  # protected by the rook below
            (R, P.ROOK, "e13"),
        ],
        active=(R, Y, G),
    )
    match = Match(game, quiet_rules())
    match.walking.append(B)

    squares = {m.to_square for m in match._walking_moves(B)}

    assert "e9" not in squares


def test_walking_king_captures_score_nothing():
    game = game_from(
        [
            (R, P.KING, "e4"), (Y, P.KING, "j13"), (G, P.KING, "k6"),
            (B, P.KING, "d8"),
            (R, P.KNIGHT, "e9"),
        ],
        active=(R, Y, G),
    )
    match = Match(game, quiet_rules())
    match.walking.append(B)
    match.game.turn = B
    match._start_turn()          # blue's king walks (maybe capturing)

    assert match.points[B] == 0


def stalemated_walking_king(active):
    # Blue's walking king on a8 boxed in by a red queen and rook.
    return game_from(
        [
            (B, P.KING, "a8"),
            (R, P.QUEEN, "c7"),
            (R, P.ROOK, "b11"),
            (R, P.KING, "e4"),
            (Y, P.KING, "j13"),
            (G, P.KING, "k6"),
        ],
        turn=R,
        active=active,
    )


def test_stalemated_walking_king_splits_20_between_three_players():
    game = stalemated_walking_king((R, Y, G))
    match = Match(game, quiet_rules())
    match.walking.append(B)
    match.eliminated[B] = "resign"

    assert not is_in_check(game.board, B)
    assert match._walking_moves(B) == []

    play_key(match, "e4", "f4")              # red moves; blue is next

    assert [match.points[c] for c in (R, Y, G)] == [7, 7, 7]
    assert match.points[B] == 0
    assert B not in match.walking
    assert not match.over


def test_stalemated_walking_king_splits_20_between_two_players():
    game = stalemated_walking_king((R, G))
    match = Match(game, quiet_rules())
    match.walking.append(B)
    match.eliminated[B] = "resign"

    play_key(match, "e4", "f4")

    assert match.points[R] == match.points[G] == 10


def test_checkmated_walking_king_scores_the_mate_for_the_mover():
    # chess.com credits 20 for mating a walking king (game 111919199,
    # round 146: Green 54 + 20 + 10 = 84 in the real result)
    game = game_from(
        MATE_POSITION, turn=R, active=(R, Y, G)
    )
    match = Match(game, quiet_rules())
    match.walking.append(B)
    match.eliminated[B] = "resign"

    assert is_in_check(game.board, B)
    play_key(match, "e4", "f4")

    assert B not in match.walking
    assert match.points[R] == 20
    assert sum(match.points.values()) == 20


def test_live_kings_count_only_walking_kings_still_on_the_board():
    # Blue resigned (walking), then is stalemated away; green resigns,
    # then yellow: red is last and gets only the walking kings left.
    game = stalemated_walking_king((R, Y, G))
    match = Match(game, quiet_rules())
    match.walking.append(B)
    match.eliminated[B] = "resign"

    play_key(match, "e4", "f4")             # blue's king is stalemated
    match.resign(Y)
    match.resign(G)

    assert match.over
    assert match.points[R] == 7 + 40        # share of the pool + 2 kings


def test_claim_win_pays_20_for_every_walking_king_including_the_claimers():
    # was "only 20" (an assumption); game 112593760 paid Green +40
    match = two_left_match(30)
    match.walking.append(Y)

    match.claim_win(R)

    assert match.points[B] == 40


def test_checkmate_points_are_not_paid_to_a_player_who_is_out():
    game = game_from(MATE_POSITION, turn=R, active=(R, B, G))
    match = Match(game, quiet_rules())

    match._checkmated(B, credit=Y)         # yellow is not in the game

    assert match.eliminated[B] == "checkmate"
    assert sum(match.points.values()) == 0


# ---------------------------------------------------------------
# Walking kings can be switched off (analysis)
# ---------------------------------------------------------------

def _play_rounds(match, rounds):
    for _ in range(rounds):
        match.play(sorted(match.legal_moves(), key=move_key)[0])


def test_walking_king_moves_by_default_and_stays_when_switched_off():
    for walking, expect_moved in ((True, True), (False, False)):
        match = Match(rules=quiet_rules(walking_kings_move=walking), seed=3)
        match.resign(B)

        start = match.game.board.king_of(B).square
        _play_rounds(match, 12)

        moved = match.game.board.king_of(B).square != start

        assert moved == expect_moved
        assert match.walking == [B]
        assert not match.over


def test_switched_off_king_still_counts_as_live_at_the_end():
    match = Match(rules=quiet_rules(walking_kings_move=False))
    match.resign(B)
    match.resign(Y)
    match.flag(G)

    assert match.points[R] == 60


# ---------------------------------------------------------------
# A checkmate restarts the 50-move count
# ---------------------------------------------------------------

def _mate_in_one_match(limit):
    game = game_from([
        (B, P.KING, "a8"), (R, P.ROOK, "h7"), (R, P.ROOK, "h9"),
        (R, P.QUEEN, "f4"), (R, P.KING, "e2"),
        (Y, P.KING, "j12"), (G, P.KING, "k6"),
    ])

    return Match(game, quiet_rules(no_progress_draw_moves=limit))


def test_checkmate_resets_the_fifty_move_count():
    match = _mate_in_one_match(3)

    play_key(match, "f4", "f8")                 # mates blue
    assert match.eliminated[B] == "checkmate"

    after_mate = 0

    while not match.over:
        match.play(quiet_move(match))
        after_mate += 1
        assert after_mate < 30

    # Counting restarted on blue's (empty) turn: three blue turns pass
    # after nine moves by the others. Without the reset, red's own count
    # would have ended it after six.
    assert match.result.reason == "no_progress"
    assert after_mate == 9


def test_discovered_check_by_a_third_player_counts_for_the_mover():
    """The bishop checks Blue directly while moving off the line of
    Green's queen, which checks Yellow: two kings in check after the move,
    credited to the mover (chess.com variants server)."""
    game = game_from([
        (R, P.KING, "h1"), (R, P.BISHOP, "m8"),
        (B, P.KING, "f7"),
        (Y, P.KING, "k8"),
        (G, P.KING, "n12"), (G, P.QUEEN, "n8"),
    ])
    match = Match(game, quiet_rules())
    play_key(match, "m8", "j11")

    assert is_in_check(game.board, B) and is_in_check(game.board, Y)
    assert match.points[R] == 1


def test_claim_win_scores_like_a_resignation_with_other_walking_kings():
    # game 112593760: Yellow's king already walked (timeout), then Red
    # claimed: the survivor got 20 for each walking king ("Green +40").
    match = Match()
    match._eliminate(Y, "flag")
    match._eliminate(G, "checkmate")
    match.points = {R: 80, B: 26, Y: 11, G: 0}
    assert match.can_claim_win(R)

    match.claim_win(R)

    assert match.result.reason == "claim_win"
    assert match.points[B] == 26 + 40


def test_worth_claiming_counts_the_payout_for_walking_kings():
    # lead 25: fine with no walking king (payout 20) ...
    match = two_left_match(0)
    match.points = {R: 50, B: 25, Y: 0, G: 0}
    assert match.can_claim_win(R) and match.worth_claiming(R)

    # ... but with one already walking the survivor would get 40 and win
    match.walking.append(Y)
    assert match.can_claim_win(R)
    assert not match.worth_claiming(R)

    # a lead of 43 survives it (game 112593760: 80 against 37 + 40)
    match.points = {R: 80, B: 37, Y: 0, G: 0}
    assert match.worth_claiming(R)