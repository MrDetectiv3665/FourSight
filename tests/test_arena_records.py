"""Arena game records: replay and the chess.com checkmate notation."""

import os
import random

from foursight.match import Match
from foursight.pgn import format_pgn
from foursight.replay import replay

HERE = os.path.dirname(__file__)


def _body(path):
    text = open(path, encoding="utf-8").read()
    return "\n".join(l for l in text.splitlines() if l[:1].isdigit())


def test_arena_233_replays_to_its_result():
    match = replay(_body(os.path.join(HERE, "..", "data", "arena_games",
                                      "arena_233.txt")))
    points = [match.points[c] for c in sorted(match.points,
                                              key=lambda c: c.value)]

    # The record came from an older engine that paid a flat 10 each for the
    # draw; the three players still in now share 40 points (13 each).
    assert points == [39, 127, 45, 69]
    assert match.result.reason == "insufficient_material"


def _random_game(seed):
    rng = random.Random(seed)
    match = Match(rng=rng) if "rng" in Match.__init__.__code__.co_varnames \
        else Match()

    for _ in range(400):
        if match.over:
            break

        match.play(rng.choice(match.legal_moves()))

    return match


def test_written_record_replays_with_mates_on_the_mating_move():
    mated = 0

    for seed in range(12):
        match = _random_game(seed)
        text = format_pgn(match)
        body = "\n".join(l for l in text.splitlines() if l[:1].isdigit())

        assert " .. #" not in body and not body.startswith("#")
        mated += sum(1 for e in match.notation if e[1].startswith("#"))

        again = replay(body)
        assert dict(again.points) == dict(match.points), seed

    assert mated > 0


def test_arena_212_replays_to_its_result():
    # the record ends with "R": the replayer plays it as a resignation, so
    # only the points are compared (the server wrote "Claimed win").
    match = replay(_body(os.path.join(HERE, "..", "data", "arena_games",
                                      "arena_212.txt")))
    points = [match.points[c] for c in sorted(match.points,
                                              key=lambda c: c.value)]

    assert points == [15, 56, 9, 53]


def _arena_233_before(rnd):
    text = open(os.path.join(HERE, "..", "data", "arena_games",
                             "arena_233.txt")).read()
    lines = [l for l in text.split("\n") if l[:1].isdigit()]

    return replay("\n".join(lines[:rnd - 1]))


def _depth_one_best(match, savethreat):
    from foursight.arena import SearchPlayer

    bot = SearchPlayer(1, 1, evaluator="placement", qdepth=0, prune=True,
                       tiered=True, beam=8, savethreat=savethreat)
    bot._prepare(match)
    moves = sorted(match.legal_moves(),
                   key=lambda m: (m.from_square, m.to_square,
                                  str(m.promotion)))
    scores = bot._root_scores(match.game, moves, 1)
    best = max(scores)

    return {(m.from_square, m.to_square)
            for m, s in zip(moves, scores) if s == best}


def test_depth_one_rule_saves_the_knight_a_pawn_attacks():
    # arena.233 rounds 3 and 4, Red: Nk3 is attacked by Green's pawn on
    # l4 (a pawn recapture only halves the loss). A depth-1 search leaves
    # it there; with the rule on, only knight moves score best.
    for rnd in (3, 4):
        match = _arena_233_before(rnd)
        plain = _depth_one_best(match, False)
        saved = _depth_one_best(match, True)

        assert any(frm != "k3" for frm, _ in plain), rnd
        assert saved and all(frm == "k3" for frm, _ in saved), rnd


def test_save_token_builds_the_rule_in():
    from foursight.botspecs import make_factory

    assert make_factory("placement:auto:save:mt1")(1).savethreat
    # saveall is the default for timed placement bots; nosave switches it off
    assert make_factory("placement:auto:mt1")(1).savethreat
    assert make_factory("placement:auto:mt1")(1).SAVE_MAX_DEPTH > 1
    assert make_factory("placement:auto:save:mt1")(1).SAVE_MAX_DEPTH == 1
    assert not make_factory("placement:auto:nosave:mt1")(1).savethreat
    assert not make_factory("placement:2")(1).savethreat


def test_new_real_games_replay_to_their_results():
    cases = {
        "112531352": [21, 74, 24, 68],
        "112541563": [30, 65, 14, 67],
        "112543161": [54, 66, 15, 75],
    }

    for number, expected in cases.items():
        match = replay(_body(os.path.join(HERE, "..", "data", "games",
                                          f"game_{number}.txt")))
        points = [match.points[c] for c in sorted(match.points,
                                                  key=lambda c: c.value)]

        assert points == expected, number


def test_melee_game_matches_chesscom_score_before_the_illegal_mate():
    # A chess-melee game (user as Red). chess.com cut it off before Blue's
    # Kc5-d6#, which it calls illegal; up to there our rules give the same
    # 32-30-36-32 chess.com did.
    path = os.path.join(HERE, "..", "data", "games", "melee_user_red.txt")
    match = replay(_body(path))
    points = [match.points[c] for c in sorted(match.points,
                                              key=lambda c: c.value)]

    assert points == [32, 30, 36, 32]
    assert not match.over


def test_live_king_may_not_step_next_to_a_walking_king():
    # chess-melee game, round 64: Red's king walks on d7. Blue's Kc5-d6
    # would stand next to it; chess.com calls that illegal (the walking
    # king could take it, and could never score).
    path = os.path.join(HERE, "..", "data", "games", "melee_user_red.txt")
    match = replay(_body(path))

    moves = {(m.from_square, m.to_square) for m in match.legal_moves()}

    assert match.turn.name == "BLUE"
    assert ("c5", "d6") not in moves
    assert ("c5", "d5") in moves                    # not adjacent to d7
    assert match.game.walking == list(match.walking)


def _header(text, key):
    import re

    found = re.search(r'\[%s "([^"]*)"\]' % key, text)

    return found.group(1) if found else ""


def test_every_real_game_replays_to_its_result_line():
    # All saved chess.com games: the replay must reproduce each player's
    # points exactly (players are matched by name; the Result line is not
    # always in seat order).
    import glob
    import re

    checked = 0

    for path in sorted(glob.glob(os.path.join(HERE, "..", "data", "games",
                                              "game_*.txt"))):
        text = open(path, encoding="utf-8").read()
        names = [_header(text, c) for c in ("Red", "Blue", "Yellow", "Green")]
        want = {n: int(p) for n, p in
                re.findall(r"(\S+): (\d+)", _header(text, "Result"))}

        if len(set(names)) < 4 or set(names) - set(want):
            continue

        match = replay(_body(path))
        got = [match.points[c] for c in sorted(match.points,
                                               key=lambda c: c.value)]

        assert got == [want[n] for n in names], os.path.basename(path)
        checked += 1

    assert checked >= 40


def test_walking_king_mate_is_immediate_and_resign_suffix_is_a_move_first():
    # game 112075097: "Kb8-a9R" is a move then a resignation; Yellow's
    # "Qb7-b9+#" mates that walking king at once, so after Red takes the
    # queen Blue still never moves again.
    path = os.path.join(HERE, "..", "data", "games", "game_112075097.txt")
    match = replay(_body(path))

    assert match.points[match.game.turn.__class__.RED] == 65
    assert "BLUE" not in [c.name for c in match.walking]


def test_mate_is_written_after_all_the_check_marks():
    # chess.com: the mating move keeps one "+" per checked king (the mated
    # one too) and then "#"; the mated player has no entry of their own.
    import glob

    seen = 0

    for path in sorted(glob.glob(os.path.join(HERE, "..", "data", "games",
                                              "game_*.txt")))[:6]:
        match = replay(_body(path))
        body = "\n".join(l for l in format_pgn(match).splitlines()
                         if l[:1].isdigit())

        assert " .. #" not in body

        again = replay(body)
        assert dict(again.points) == dict(match.points), path
        seen += body.count("+#") + body.count("++#")

    assert seen > 0


def test_insufficient_material_shares_the_king_points():
    # game 107501385: three kings left and Red's king walking: the 60 points
    # (20 for each of the other three kings) are shared, 20 each.
    path = os.path.join(HERE, "..", "data", "games", "game_107501385.txt")
    match = replay(_body(path))

    assert match.result.reason == "insufficient_material"
    assert [match.points[c] for c in sorted(match.points,
                                            key=lambda c: c.value)] == \
        [34, 60, 66, 69]


def test_mate_with_stalemate_marker_and_castle_as_first_walk():
    # game 101044784: "Qd11xKd14#S" (the S is only a consequence);
    # game 100770855 (kept apart until its score is checked): a flagged
    # player's first walk "O-OT" is a castle.
    path = os.path.join(HERE, "..", "data", "games", "game_101044784.txt")
    match = replay(_body(path))

    assert [match.points[c] for c in sorted(match.points,
                                            key=lambda c: c.value)] == \
        [105, 35, 30, 30]

    other = os.path.join(HERE, "..", "data", "unmatched",
                         "game_100770855.txt")
    castled = replay(_body(other))

    assert castled.points[sorted(castled.points,
                                 key=lambda c: c.value)[0]] == 4


def test_capturing_a_flagged_walking_king_is_a_checkmate():
    # game 112473171: Red flags while in check with no move; Blue then takes
    # the walking king (+20 to Blue, nothing for anybody else).
    path = os.path.join(HERE, "..", "data", "games", "game_112473171.txt")
    match = replay(_body(path))
    points = [match.points[c] for c in sorted(match.points,
                                              key=lambda c: c.value)]
    assert points == [15, 58, 43, 73]


def test_move_then_resign_is_one_entry_in_written_records():
    path = os.path.join(HERE, "..", "data", "games", "game_100702352.txt")
    match = replay(_body(path))
    body = "\n".join(l for l in format_pgn(match).splitlines()
                     if l[:1].isdigit())
    assert "13. Kh1-i1R .. " in body
    assert dict(replay(body).points) == dict(match.points)


def test_record_log_two_mates_in_a_row():
    # Two mated slots after one another (the second looks back past the
    # first, already merged into its mating move) used to crash the writer.
    from types import SimpleNamespace
    from foursight.pgn import record_log
    from foursight.pieces import Color as C

    match = SimpleNamespace(
        notation=[(C.RED, "Qa1-a5+"), (C.BLUE, "#"), (C.YELLOW, "#"),
                  (C.GREEN, "g1-g2")],
        mate_info={C.BLUE: (C.RED, True), C.YELLOW: (C.RED, True)},
    )
    log = record_log(match)
    assert log[0] == (C.RED, "Qa1-a5#") or log[0][1].count("#") >= 1
    assert log[-1] == (C.GREEN, "g1-g2")


def test_pseudo_live_captures_match_generate_moves():
    # The fast path (attack squares) must give the captures generate_moves
    # does, in the same order, for every piece type.
    import glob
    from foursight.movegen import generate_moves
    from foursight.replay import entries
    from foursight.rules import pseudo_live_captures
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "tools"))
    import tactic_suite as ts

    checked = 0

    for path in sorted(glob.glob(os.path.join(HERE, "..", "data", "games",
                                              "game_*.txt")))[:4]:
        lines = [l for l in open(path, encoding="utf-8").read().splitlines()
                 if l[:1].isdigit()]
        ents = entries("\n".join(lines))

        for index in range(10, len(ents), 23):
            match = ts.prefix(ents, index)

            for color in match.game.active_players:
                old = []

                for piece in match.game.board.pieces_of_color(color):
                    if piece.is_active():
                        old += [m for m in generate_moves(match.game.board, piece)
                                if m.captured_piece is not None
                                and not m.captured_piece.zombie]

                new = pseudo_live_captures(match.game, color)
                key = lambda ms: [(m.from_square, m.to_square, m.promotion,
                                   m.is_en_passant) for m in ms]
                assert key(new) == key(old)
                checked += 1

    assert checked > 20


def test_arena_22_replays_with_the_servers_better_move_notes():
    # "Qh7xd7+ ( .. Qh7-h4# )": the bracket is the server's note, not a move.
    match = replay(_body(os.path.join(HERE, "..", "data", "arena_games",
                                      "arena_22.txt")))
    points = [match.points[c] for c in sorted(match.points,
                                              key=lambda c: c.value)]
    assert points == [7, 45, 66, 11]


def test_search_sees_a_mate_made_on_another_players_check():
    # arena.22 round 13: Red's king is checked by Blue's queen; Yellow's
    # Qh7-h4 takes away the last escape. That is Yellow's checkmate (+20),
    # which the search used to miss (it needed the mover to give the check).
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "tools"))
    import tactic_suite as ts
    from foursight.botspecs import make_factory
    from foursight.replay import entries

    path = os.path.join(HERE, "..", "data", "arena_games", "arena_22.txt")
    ents = entries(_body(path))
    match = ts.prefix(ents, ents.index("Qh7xd7+"))
    moves = sorted(match.legal_moves(), key=lambda m: (m.from_square,
                                                       m.to_square))
    bot = make_factory("placement:auto:qevade")(1)
    bot._prepare(match)
    scores = bot._root_scores(match.game, moves, 1)
    by = {(m.from_square, m.to_square): s for m, s in zip(moves, scores)}
    assert by[("h7", "h4")] > by[("h7", "d7")] + 0.5


def test_play_game_can_start_a_game_taken_from_the_middle_of_another():
    from foursight.arena import play_game
    from foursight.botspecs import make_factory
    from foursight.pieces import Color
    from foursight.match import Match

    game = Match().game
    game.points[Color.RED] = 7
    players = {c: make_factory("random")(i) for i, c in enumerate(Color)}
    outcome = play_game(players, None, max_plies=4, game=game,
                        points={Color.RED: 7})

    assert outcome.result.points[Color.RED] >= 7      # not reset to 0


def test_a_match_started_from_the_middle_keeps_walking_kings():
    from foursight.game import Game
    from foursight.match import Match
    from foursight.pieces import Color

    game = Game()
    game.board.load_starting_position()
    game.active_players = [c for c in Color if c is not Color.GREEN]
    game.walking = [Color.GREEN]
    match = Match(game, walking_king_random=False)

    assert match.walking == [Color.GREEN]
    assert Color.GREEN in match.eliminated
