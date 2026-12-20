"""
End-to-end checks on positions from real games (data/games): moves the
engine must not play, and good human moves its filter must not veto.
Each case names the game, the round and the seat that is to move.
"""

from foursight import blunders as B
from foursight.arena import SearchPlayer
from foursight.replay import replay


def position_before(game_no, rnd, seat):
    """The match just before token `seat` (0 = first) of round `rnd`."""
    text = open(f"data/games/game_{game_no}.txt").read()
    lines = [l for l in text.split("\n") if l[:1].isdigit()]
    tokens = lines[rnd - 1].split(" .. ")
    tokens[0] = tokens[0].split(". ", 1)[1]
    head = "\n".join(lines[:rnd - 1])

    if seat:
        head += f"\n{rnd}. " + " .. ".join(tokens[:seat])

    return replay(head)


def root_values(match, depth, **options):
    settings = dict(evaluator="placement", qdepth=2, quick_q=True,
                    prune=True, tiered=True, beam=8, qsee=True)
    settings.update(options)
    bot = SearchPlayer(2, 1, **settings)
    bot._prepare(match)
    game = match.game
    moves = sorted(match.legal_moves(),
                   key=lambda m: (m.from_square, m.to_square,
                                  str(m.promotion)))
    scores = bot._root_scores(game, moves, depth)

    return {(m.from_square, m.to_square): s for m, s in zip(moves, scores)}


def best_move(values):
    return max(values, key=values.get)


def test_blue_queen_attacked_by_a_pawn_does_not_grab_a_pawn_into_a_trap():
    # game 112593760, round 18, Blue: after f2-f3 the queen on e4 must
    # move. Qxj4 lands on a square Red's bishop and pawn attack (the pawn
    # is pinned, but only a helpful Green would keep it that way); Blue
    # played Qa8.
    match = position_before("112593760", 18, 1)

    for options in ({}, {"qsee": False}, {"qsee": False, "qevade": True}):
        values = root_values(match, 2, **options)
        assert best_move(values) != ("e4", "j4"), options


def test_the_filter_lets_yellows_checking_bishop_captures_through():
    # game 112545590, rounds 7 and 8: Bg13xc9+ and Bc9xb8+ (a cooperative
    # mating plan with Red) leave a rook en prise that was already hanging
    for rnd, source, target in ((7, "g13", "c9"), (8, "c9", "b8")):
        match = position_before("112545590", rnd, 2)
        game = match.game
        move = next(m for m in match.legal_moves()
                    if (m.from_square, m.to_square) == (source, target))
        game.make_move(move)

        try:
            assert not B.is_obvious_blunder(game, move)
            assert not B.leaves_piece_hanging(game, move, new_only=True)
        finally:
            game.undo_move()


def test_the_engine_finds_yellows_bishop_takes_knight_with_check():
    # game 112545590, round 8: Bc9xNb8+ is the engine's own best move too
    match = position_before("112545590", 8, 2)

    assert best_move(root_values(match, 3)) == ("c9", "b8")


def _coop_flags(match, **limits):
    from foursight import blunders as Bl

    game = match.game
    game.points = dict(match.points)
    saved = (Bl.COOP_MIN_COMPENSATION, Bl.COOP_DANGER_MARGIN)
    Bl.COOP_MIN_COMPENSATION = limits.get("comp", saved[0])
    Bl.COOP_DANGER_MARGIN = limits.get("margin", saved[1])
    flagged = set()

    try:
        for move in match.legal_moves():
            game.make_move(move)

            try:
                if Bl.coop_mate_threat(game, move):
                    flagged.add((move.from_square, move.to_square))
            finally:
                game.undo_move()
    finally:
        Bl.COOP_MIN_COMPENSATION, Bl.COOP_DANGER_MARGIN = saved

    return flagged


def _arena_212_before_yellow_round_6():
    text = open("data/arena_games/arena_212.txt").read()
    lines = [l for l in text.split("\n") if l[:1].isdigit()]
    tokens = lines[5].split(" .. ")
    tokens[0] = tokens[0].split(". ", 1)[1]

    return replay("\n".join(lines[:5]) + "\n6. " + " .. ".join(tokens[:2]))


def test_coop_mate_filter_flags_the_move_that_allowed_red_and_blue_to_mate():
    # arena.212 round 6, Yellow: after Rd14-d13 Red checks with Rf10xBf14
    # (taking a bishop), Blue plays Re12-f12 and Yellow has no move.
    # Ne14-f12 (the deeper searches' choice) is not mated that way.
    flagged = _coop_flags(_arena_212_before_yellow_round_6())

    assert ("d14", "d13") in flagged
    assert ("e14", "f12") not in flagged


def test_coop_mate_is_ignored_when_the_setter_gains_nothing():
    # the same position, but no capture is worth the plan to the setter
    # and nobody leads by enough to be worth a sacrifice
    flagged = _coop_flags(_arena_212_before_yellow_round_6(), comp=99)

    assert flagged == set()


def test_coop_mate_counts_when_the_mover_is_dangerous():
    match = _arena_212_before_yellow_round_6()
    match.points[match.turn] = 60               # a runaway leader

    flagged = _coop_flags(match, comp=99, margin=10)

    assert ("d14", "d13") in flagged


def _prefix_match(game_file, round_number, color_index):
    """The position before the move of seat `color_index` (0 Red .. 3 Green)
    in round `round_number` of a real game."""
    import os
    from foursight.replay import entries, parse_move
    from foursight.match import Match

    path = os.path.join(os.path.dirname(__file__), "..", "data", "games",
                        game_file)
    lines = [l for l in open(path, encoding="utf-8").read().splitlines()
             if l[:1].isdigit()]
    ents = entries("\n".join(lines))
    match = Match(walking_king_random=False)

    for entry in ents:
        if match.ply >= (round_number - 1) * 4 and match.turn.value - 1 == color_index:
            break

        who = match.turn

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R") and len(entry) > 1
        token = entry[:-1] if flagged or resigned else entry

        if flagged:
            match.flag(who)

        if token:
            match.play(parse_move(match, token))

            if resigned and not match.over:
                match.resign(who)

    return match


def test_search_values_mating_a_walking_king():
    # game 100702352 round 30: Red's king walks, Yellow's Rh4xk4 mates it
    # (+20). The search used to see nothing in it.
    from foursight.arena import SearchPlayer

    match = _prefix_match("game_100702352.txt", 30, 2)
    moves = sorted(match.legal_moves(),
                   key=lambda m: (m.from_square, m.to_square))
    bot = SearchPlayer(1, 1, evaluator="placement", qdepth=1)
    bot._prepare(match)
    scores = bot._root_scores(match.game, moves, 1)
    best = moves[scores.index(max(scores))]

    assert (best.from_square, best.to_square) == ("h4", "k4")
