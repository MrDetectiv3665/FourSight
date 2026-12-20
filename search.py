import time

from foursight.evaluation import evaluate
from foursight.rules import (
    generate_all_legal_moves, generate_legal_live_captures, has_legal_move,
)
from foursight.pieces import PieceType
from foursight.rules import (
    _attacked_by_any_other_color, _king_safety, attacked_by_any, is_in_check,
    is_legal_capture, is_square_attacked, pseudo_live_captures,
)
from foursight.searchstats import SearchStats
from foursight.evaluation import evaluate_position
from foursight.evaluation import evaluate_all_players
from foursight.blunders import (
    _points, exchange_loss, is_obvious_blunder, leaves_piece_hanging,
)
from foursight.draws import insufficient_material
from foursight.ordering import (
    order_captures_quick, order_cheap, order_tiered,
)
from foursight.treerules import (
    after_move, claim_position, draw_position, no_progress, repetition_key,
    restore_counters, step_counters, uses_rules, walking_king_moves_as,
)
from foursight.pieces import Color
from foursight.placement import (
    PlacementParams, evaluate_placement, evaluate_terminal,
)

# --------------------------------------------------
# Move ordering
# --------------------------------------------------
#
# Scores are only used to sort, in units of "centipawns of material"
# so they are easy to read. Nothing here changes which moves are legal
# or what the search returns when it looks at every move; it only
# decides the order (matters for tie-breaks and for any search that
# looks at fewer than all moves).

# What the MOVING piece is worth to its owner (what is lost if it is
# captured). A promoted queen still moves like a queen.
MATERIAL_VALUES = {
    PieceType.PAWN: 100,
    PieceType.KNIGHT: 300,
    PieceType.BISHOP: 500,
    PieceType.ROOK: 500,
    PieceType.QUEEN: 900,
    PieceType.DENOTED_QUEEN: 900,
    PieceType.KING: 100000,
}

# What CAPTURING a piece is worth, following the scoring rules
# (pawn 1, knight 3, bishop 5, rook 5, queen 9, promoted queen 1,
# king 20). The promoted queen is ordered well above its 1 point
# because taking it also takes away a queen that could hurt the
# leaderboard. ASSUMPTION: 400 is a placeholder (between knight and
# bishop); tune it with arena games.
CAPTURE_VALUES = {
    PieceType.PAWN: 100,
    PieceType.KNIGHT: 300,
    PieceType.BISHOP: 500,
    PieceType.ROOK: 500,
    PieceType.QUEEN: 900,
    PieceType.DENOTED_QUEEN: 400,
    PieceType.KING: 2000,
}

# Capturing a dead piece scores no points, so it is ordered as a
# quiet move (a small bonus: it can open a line).
DEAD_CAPTURE_BONUS = 20

PROMOTION_BONUS = 100000
CHECK_BONUS = 400                 # per opponent king left in check
MULTI_CHECK_BONUS = {2: 1000, 3: 4000}      # extra, two / three kings
HANGING_ESCAPE_FRACTION = 1.0     # x piece value if it moves out of danger
UNSAFE_SQUARE_FRACTION = 1.0      # x piece value lost by moving into danger
DEFENDED_UNSAFE_FRACTION = 0.25   # ... when the square is defended
MATE_BONUS = 1000000
TT_BONUS = 2000000
PV_BONUS = 3000000

DEFAULT_SEARCH_ROUNDS = 1


def score_promotion(move):

    if move.promotion is None:
        return 0

    return PROMOTION_BONUS


def score_capture(move):
    """Most valuable victim, least valuable attacker (by scoring points)."""

    victim = move.captured_piece

    if victim is None:
        return 0

    if victim.zombie:
        return DEAD_CAPTURE_BONUS

    return (
        11 * CAPTURE_VALUES[victim.type]
        - MATERIAL_VALUES[move.piece.type]
    )


def _opponents(game, mover):
    return [c for c in game.active_players if c != mover]


def score_check(game, move):
    """
    Bonus for moves that leave opponents' kings in check (direct or
    discovered), more for two or three at once. Needs the move made, so
    it is only used when ordering thoroughly.
    """

    mover = move.piece.color
    opponents = _opponents(game, mover)

    game.make_move(move)

    board = game.board
    checked = 0

    for color in opponents:
        king = board.king_of(color)

        if king is not None and is_square_attacked(
            board, king.square, mover
        ):
            checked += 1

    game.undo_move()

    if not checked:
        return 0

    return CHECK_BONUS * checked + MULTI_CHECK_BONUS.get(checked, 0)


def score_mate(game, move):

    return 0


def score_safety(game, move, escape=True, unsafe=True):
    """
    Does the move save a piece that is being attacked and is not
    defended, or move a piece onto a square an opponent attacks? Looks
    at the board as it is before the move (so it ignores the moving
    piece unblocking or blocking lines).
    """

    board = game.board
    mover = move.piece.color
    opponents = _opponents(game, mover)
    value = MATERIAL_VALUES[move.piece.type]

    if move.piece.type is PieceType.KING:
        value = 300         # a king is never "lost" this way; keep it modest

    def attacked(square):
        return any(
            is_square_attacked(board, square, c) for c in opponents
        )

    def defended(square):
        return is_square_attacked(board, square, mover)

    score = 0

    if escape and attacked(move.from_square) and not defended(move.from_square):
        score += HANGING_ESCAPE_FRACTION * value

    if unsafe and attacked(move.to_square):
        if defended(move.to_square):
            score -= DEFENDED_UNSAFE_FRACTION * value
        else:
            score -= UNSAFE_SQUARE_FRACTION * value

    return int(score)


def score_threat(move):

    return 0


def move_order_score(game, move, thorough=False, safety=False):

    score = 0

    score += score_promotion(move)
    score += score_mate(game, move)
    score += score_capture(move)
    score += score_threat(move)

    if thorough:
        score += score_check(game, move)

    # Measured WORSE than leaving it out with the current evaluation
    # (tools/order_rank.py: median rank of the exact-best move 11 -> 19),
    # so it is off unless asked for.
    if safety:
        score += score_safety(game, move)

    return score


def order_moves(game, moves, thorough=False, safety=False):
    """
    Sorts `moves` in place, best-scoring first.

    Moves with equal scores are put in a fixed order by squares, not by
    the order the pieces happen to sit in board._pieces. That dict order
    changes as pieces are captured and restored, so without this the
    search's choice among equal moves depended on the history of the
    search, and differed between processes in a parallel search.

    thorough=False scores promotions and captures only (cheap, used at
    every node). thorough=True also scores checks and multiple checks (a
    make/undo per move: used at the root). safety=True adds the
    attacked-piece terms (see move_order_score).
    """

    moves.sort(
        key=lambda m: (m.from_square, m.to_square, str(m.promotion))
    )

    moves.sort(
        key=lambda move: move_order_score(game, move, thorough, safety),
        reverse=True,
    )


def evaluate_leaf(game):
    """The evaluation chosen by game.evaluator ("classic"/"placement")."""

    if game.evaluator == "placement":
        if game.rules_in_search:
            claim = claim_position(game)

            if claim is not None and game.claim_always:
                return claim

            if claim is not None:
                stand = _stand(game)

                if (
                    claim.players[game.turn].total()
                    > stand.players[game.turn].total()
                ):
                    return claim

                return stand

        return _stand(game)

    return evaluate_all_players(game)


def _stand(game):
    if game.evaluator == "placement":
        if (
            game.rules_in_search and game.insufficient_draw
            and insufficient_material(game)
        ):
            # A drawn position: every player still in the game gets the
            # draw points, then the standings decide.
            return evaluate_placement(
                game,
                extra_points={
                    c: game.draw_points for c in game.active_players
                },
            )

        return evaluate_placement(game)

    return evaluate_all_players(game)


def walkers_mated_by_last_move(game, mover):
    """
    Walking kings the move just made by `mover` has checkmated (or taken: a
    walking king left capturable is taken by its capturer): the mover earns
    the walking-king checkmate points at once and the king is out. Games
    112473171 and 100702352 on the server paid 20 for these.
    """
    if not game.walking:
        return []

    last = game.history[-1] if game.history else None
    taken = last.captured_piece if last is not None else None
    out = []

    for color in game.walking:
        if color == mover:
            continue

        if (taken is not None and taken.type is PieceType.KING
                and taken.color == color):
            out.append(color)
            continue

        king = game.board.king_of(color)

        if (king is not None and is_in_check(game.board, color)
                and not walking_king_moves_as(game, color)):
            out.append(color)

    return out


def apply_walker_mates(game, mover, walkers, points):
    saved = list(game.walking)
    game.walking = [c for c in game.walking if c not in walkers]
    game.points[mover] += points * len(walkers)

    return saved


def undo_walker_mates(game, mover, walkers, points, saved):
    game.walking = saved
    game.points[mover] -= points * len(walkers)


def mated_by_last_move(game, mover):
    """
    The colors the move just made by `mover` has checkmated. A checkmate
    counts at once, on the mating move, not when the mated player's turn
    comes, so a mate several plies away from the mated player's turn is
    seen as the end of the line.
    """
    mated = []

    # A king that was taken (it had been left capturable) is a checkmate.
    last = game.history[-1] if game.history else None
    taken = last.captured_piece if last is not None else None

    if (
        taken is not None and taken.type is PieceType.KING
        and not taken.zombie and taken.color != mover
        and taken.color in game.active_players
    ):
        mated.append(taken.color)

    for color in game.active_players:
        if color == mover or color in mated:
            continue

        king = game.board.king_of(color)

        # The check may be another player's: a move that takes away the last
        # escape of a king someone else attacks is the mate, and earns the
        # points (arena.22: Qh7-h4# against Red, checked by Blue's queen).
        if (
            king is not None
            and is_in_check(game.board, color)
            and not has_legal_move(game, color)
        ):
            mated.append(color)

    return mated


def evaluate_mate(game, mover, mated):
    """Terminal value: `mover` gets the checkmate points, `mated` are out."""
    game.search_stats.evaluations += 1

    if game.evaluator != "placement":
        return evaluate_all_players(game)

    params = game.eval_params or PlacementParams()

    return evaluate_placement(
        game, params,
        extra_points={mover: params.checkmate_points * len(mated)},
        out=tuple(mated),
    )


def evaluate_dead_end(game):
    """The player to move has no legal move (mate or stalemate)."""

    if game.evaluator == "placement":
        return evaluate_terminal(game)

    return evaluate_all_players(game)


def penalize(position, amount):
    """The evaluation with every player's expected place `amount` worse."""
    from dataclasses import replace

    from foursight.evaluation import PositionEvaluation

    return PositionEvaluation({
        color: replace(a, expected_place=a.expected_place + amount)
        for color, a in position.players.items()
    })


class SearchTimeout(Exception):
    """Raised inside search() when game.deadline has passed."""


def check_deadline(game):
    """Cheap: looks at the clock only once every 64 nodes."""
    if (
        game.deadline is not None
        and not game.search_stats.nodes & 63
        and time.perf_counter() > game.deadline
    ):
        raise SearchTimeout


def live_captures(game, moves):
    """The moves that take a live piece (dead pieces are worth nothing)."""

    return [
        m for m in moves
        if m.captured_piece is not None and not m.captured_piece.zombie
    ]


def most_threatened(game, color):
    """The piece of `color` (a knight or better, not already assumed to
    have escaped) with the biggest exchange_loss, or None when nothing
    is lost by leaving it where it is."""
    board = game.board
    opponents = [c for c in game.active_players if c != color]
    worst, found = game.prune_min_loss - 1, None
    all_four = len(game.active_players) == 4

    for piece in board.pieces_of_color(color):
        if (
            piece.zombie or piece.type is PieceType.KING
            or id(piece) in game.escaped
        ):
            continue

        # a loss never exceeds the piece's own value, so a piece worth less
        # than the worst so far (pawns, at the default) cannot win or tie
        # and needs no attack test: the same answer, found sooner
        if _points(game, piece) < worst:
            continue

        if all_four:
            attacked = _attacked_by_any_other_color(board, piece.square, color)
        else:
            attacked = attacked_by_any(board, piece.square, opponents)

        if not attacked:
            continue

        loss = exchange_loss(game, piece.square, piece, color)

        # (a tie goes to the piece on the lowest square: the order of
        # board._pieces changes as captured pieces are restored, and the
        # choice must not depend on the history of earlier searches)
        if loss > worst or (
            loss == worst and found is not None
            and _square_key(board, piece) < _square_key(board, found)
        ):
            worst, found = loss, piece

    return found


def _square_key(board, piece):
    row, col = board._name_to_coords(piece.square)

    return row * 14 + col


def quick_captures(game, mover):
    """The (at most game.q_breadth) best legal live captures of `mover`
    by the quick order, found by ordering the pseudo-legal ones first and
    testing the legality of only as many as needed, best first. The same
    captures as generating them all, testing each, ordering and cutting
    the list: the quick order scores each move on its own."""
    captures = pseudo_live_captures(game, mover)

    if game.escaped:
        captures = [m for m in captures
                    if id(m.captured_piece) not in game.escaped]

    nets = {} if game.q_filter else None
    order_captures_quick(game, captures, nets)
    safety = _king_safety(game.board, mover)
    found = []

    for move in captures:
        if nets is not None and nets[id(move)] < 0:
            continue                    # loses material: not worth resolving

        if is_legal_capture(game, move, safety):
            found.append(move)

            if len(found) >= game.q_breadth:
                break

    return found


def quiesce(game, plies, passes=0):
    """
    Capture resolution. Instead of stopping the search in the middle of
    an exchange, let the player to move either pass (keep the position as
    it is) or take a piece, for at most `plies` captures in a row. Without
    it a search that ends right after a capture misses the recapture and
    thinks it won a free piece.

    In a four-player game one player passing must not stop the others
    from capturing: a knight that Blue cannot take may still hang to
    Green, who moves three plies later. So the sequence ends only when
    every other player has passed one after another (`passes` counts
    them); a capture starts the count again.

    Returns a PositionEvaluation like search(). Each player picks, among
    passing and every capture, what is best for themselves.
    APPROXIMATION: only the top `game.q_breadth` captures (by move
    ordering) are tried, and only captures are looked at, not checks.
    """
    game.search_stats.nodes += 1
    check_deadline(game)

    if plies <= 0 or passes >= max(len(game.active_players) - 1, 1):
        game.search_stats.evaluations += 1

        return evaluate_leaf(game)

    mover = game.turn

    if game.q_evade and is_in_check(game.board, mover):
        return quiesce_evasions(game, plies, mover)

    if game.quick_q_order:
        captures = quick_captures(game, mover)
    else:
        captures = generate_legal_live_captures(game, mover)

    if not captures and not has_legal_move(game, mover):
        game.search_stats.evaluations += 1

        return evaluate_dead_end(game)

    if game.escaped:
        captures = [m for m in captures
                    if id(m.captured_piece) not in game.escaped]

    if game.quick_q_order:
        pass                            # quick_captures ordered and cut them
    elif game.tiered_ordering:
        order_tiered(game, captures)
    else:
        order_moves(game, captures)

    if not game.quick_q_order:
        del captures[game.q_breadth:]

    # Passing: the same position with the next player to move.
    # Whoever passes is taken to move their most threatened piece out of
    # the way (a threat is not a win: the piece can run), so it cannot be
    # taken by the players after them. Their other pieces stay exposed.
    saved_turn, saved_hash = game.turn, game.board.hash
    runner = most_threatened(game, mover) if game.escape_threats else None
    added = runner is not None and id(runner) not in game.escaped

    if added:
        game.escaped.add(id(runner))

    # try/finally: a search that runs out of time must leave the turn, the
    # hash and the escaped set as they were (a piece left in `escaped`
    # would stay untakeable in every later search of the game)
    try:
        game.next_turn()
        best = quiesce(game, plies, passes + 1)
    finally:
        game.turn, game.board.hash = saved_turn, saved_hash

        if added:
            game.escaped.discard(id(runner))

    best_score = best.players[mover].total()

    for move in captures:
        game.make_move(move)

        try:
            mated = (
                mated_by_last_move(game, mover)
                if game.evaluator == "placement" else []
            )

            if mated:
                position = evaluate_mate(game, mover, mated)
            else:
                game.next_turn()
                position = quiesce(game, plies - 1, 0)
        finally:
            game.undo_move()

        score = position.players[mover].total()

        if score > best_score:
            best, best_score = position, score

    return best


def quiesce_evasions(game, plies, mover):
    """
    quiesce() for a player in check: passing would leave the king where it
    is, which the rules do not allow, so they pick among their legal moves
    (all of them, not only captures). A king taken in the next plies is
    then a real mate and not an artefact of a pass.
    """
    moves = list(generate_all_legal_moves(game, mover))

    if not moves:
        game.search_stats.evaluations += 1

        return evaluate_dead_end(game)

    order_moves(game, moves)
    best, best_score = None, float("-inf")

    for move in moves:
        game.make_move(move)

        try:
            mated = (
                mated_by_last_move(game, mover)
                if game.evaluator == "placement" else []
            )

            if mated:
                position = evaluate_mate(game, mover, mated)
            else:
                game.next_turn()
                position = quiesce(game, plies - 1, 0)
        finally:
            game.undo_move()

        score = position.players[mover].total()

        if best is None or score > best_score:
            best, best_score = position, score

    return best


def play_and_search(game, move, depth, prune=False):
    """
    Make `move` for the player to move, hand the turn on and return the
    value of the position below it searched `depth` plies (then undo).
    Applies the rules the tree sees (50-move draw, walking kings).

    prune=True: a move that is an obvious blunder (foursight.blunders) is
    not searched and None is returned.
    """
    mover = game.turn
    rules = uses_rules(game)
    game.make_move(move)

    if prune and (
        is_obvious_blunder(game, move)
        or leaves_piece_hanging(game, move, new_only=True)
    ) and not (
        game.evaluator == "placement" and mated_by_last_move(game, mover)
    ):
        # (a move that checkmates is worth the 20 points whatever it leaves
        # hanging, so it is never pruned; tested only when a prune fires)
        game.search_stats.pruned += 1
        game.undo_move()

        return None

    saved = step_counters(game, move) if rules else None

    try:
        mated = (
            mated_by_last_move(game, mover)
            if game.evaluator == "placement" else []
        )

        if mated:
            return evaluate_mate(game, mover, mated)

        if rules and no_progress(game):
            game.search_stats.evaluations += 1

            return draw_position(game)

        game.next_turn()

        walkers = (
            walkers_mated_by_last_move(game, mover)
            if rules and game.walking and game.evaluator == "placement"
            else []
        )

        if walkers:
            wk = (game.eval_params or PlacementParams()).checkmate_points
            saved_walking = apply_walker_mates(game, mover, walkers, wk)

            try:
                if game.walking:
                    return after_move(game, mover,
                                      lambda: search(game, depth))

                return search(game, depth)
            finally:
                undo_walker_mates(game, mover, walkers, wk, saved_walking)

        if rules and game.walking:
            return after_move(game, mover, lambda: search(game, depth))

        return search(game, depth)
    finally:
        if rules:
            restore_counters(game, saved)

        game.undo_move()


# With two players left the placement totals (minus the expected place) sum
# to -3 (places 1 and 2); the nudge terms add up to a thousandth at most
# (measured over 57,000 returned positions), so this bounds every position.
CUT_SUM = -3.0 + 0.002


def search(game, depth):

    cutoff = game.cut
    game.cut = None
    game.search_stats.nodes += 1
    check_deadline(game)
    raw = game.board.hash       # kept up to date move by move (zobrist)
    key = raw
    rules = uses_rules(game)
    volatile = False
    rep_key = None

    if rules:
        # Repetition: the position counted with the side to move, along
        # with the positions already played in the real game.
        rep_key = repetition_key(game, raw)
        seen = game.rep_counts.get(rep_key, 0) + 1

        if game.rep_limit and seen >= game.rep_limit:
            game.search_stats.evaluations += 1

            return draw_position(game)

        # A result that depended on a repetition or on the 50-move
        # count must not be reused for other histories.
        volatile = seen >= 2 or (
            game.no_progress_limit and game.anchor is not None
            and game.anchor_count + depth >= game.no_progress_limit
        )

    if game.evaluator == "placement":
        # The same position can be reached with different points (who
        # took what), and the placement evaluation depends on points.
        # Who is still playing (and whose king only walks) matters too,
        # now that a table can live on from one move to the next.
        key = (raw, tuple(game.points[c] for c in Color),
               tuple(game.active_players), tuple(game.walking),
               game.root_color if game.coop else None)

    cached = None if volatile else game.tt.lookup(key, depth)

    if cached is not None:

        game.search_stats.tt_hits += 1

        return cached
    game.search_stats.max_depth = max(
        game.search_stats.max_depth,
        depth,
    )
    #
    # Leaf node
    #

    if depth == 0:

        if (
            game.chk_ext and game.ext_used < game.chk_ext
            and is_in_check(game.board, game.turn)
        ):
            # The player to move is in check: its replies are few and
            # forced, so look at them instead of letting quiescence guess
            # (a checked player may not "pass" and leave the king).
            game.ext_used += 1

            try:
                return search(game, 1)
            finally:
                game.ext_used -= 1

        if game.q_depth > 0:
            position = quiesce(game, game.q_depth)
        else:
            game.search_stats.evaluations += 1
            position = evaluate_leaf(game)

        if rules and rep_key is not None and seen >= 2 and game.repeat_penalty:
            # Seen before in this game: a little worse for everybody, so
            # that a side with a plan (a mate to find) does not drift
            # back into positions it has already been in.
            position = penalize(position, game.repeat_penalty)

        return position

    moves = generate_all_legal_moves(
        game,
        game.turn,
    )

    if not moves:

        game.search_stats.evaluations += 1

        return evaluate_dead_end(game)

    #
    # Move ordering
    #

    if game.tiered_ordering:
        if game.cheap_order and len(game.history) > game.root_len:
            order_cheap(game, moves)
        else:
            order_tiered(game, moves)

        if game.beam:
            beam = game.beam
            schedule = game.beam_schedule

            if schedule:
                level = max(0, len(game.history) - game.root_len - 1)
                beam = schedule[min(level, len(schedule) - 1)]

            del moves[beam:]
    else:
        order_moves(game, moves)

    current_player = game.turn
    root = game.root_color
    lean = game.coop if root is not None and current_player is not root else 0.0

    def value(position):
        # What the player to move maximises: its own total, plus a share
        # of the root player's when it can help it for free.
        total = position.players[current_player].total()

        if lean:
            total += lean * position.players[root].total()

        return total

    best_position = None
    best_score = float("-inf")
    # (two players, no coop lean, no walking kings): see CUT_SUM
    can_cut = (game.cut_enabled and not lean and not game.walking
               and game.evaluator == "placement"
               and len(game.active_players) == 2)
    cut = False

    if rules:
        claim = claim_position(game)

        if claim is not None and game.claim_always:
            return claim                # the player to move claims the win

        if claim is not None:
            best_position = claim
            best_score = value(claim)

    if rules:
        game.rep_counts[rep_key] = seen

    prune = game.prune_blunders and not is_in_check(
        game.board, current_player
    )
    skipped = []

    try:
        for move in moves:

            if can_cut and best_score > float("-inf"):
                game.cut = CUT_SUM - best_score

            try:
                position = play_and_search(game, move, depth - 1, prune)
            finally:
                game.cut = None

            if position is None:
                skipped.append(move)
                continue

            score = value(position)

            if score > best_score:

                best_score = score
                best_position = position

                if cutoff is not None and best_score >= cutoff:
                    cut = True      # the parent will not take this node
                    break

        if best_position is None:
            # Every move looked like a blunder: they are all we have.
            for move in skipped:
                position = play_and_search(game, move, depth - 1)
                score = value(position)

                if score > best_score:
                    best_score = score
                    best_position = position
    finally:
        if rules:
            if seen > 1:
                game.rep_counts[rep_key] = seen - 1
            else:
                del game.rep_counts[rep_key]

    if not volatile and not cut:
        game.tt.store(
            key,
            best_position,
            depth,
        )

        game.search_stats.tt_stores += 1

    return best_position

def rounds_to_depth(game, rounds):

    active = len(game.active_players)

    return rounds * active

def best_move(game):

    perspective = game.turn

    game.search_stats = SearchStats()

    game.search_stats.search_rounds = DEFAULT_SEARCH_ROUNDS

    best_position = None
    best_move_found = None

    for rounds in range(1, DEFAULT_SEARCH_ROUNDS + 1):

        game.search_stats.search_rounds = rounds

        current_best_move = None
        current_best_position = None

        moves = generate_all_legal_moves(game, perspective)

        order_moves(game, moves, thorough=True)

        for move in moves:

            game.make_move(move)
            game.next_turn()

            position = search(
                game,
                rounds_to_depth(game, rounds),
            )

            game.undo_move()

            if (
                current_best_position is None
                or
                position.players[perspective].total()
                >
                current_best_position.players[perspective].total()
            ):
                current_best_position = position
                current_best_move = move

        best_position = current_best_position
        best_move_found = current_best_move

    return (
        best_move_found,
        best_position.players[perspective].total(),
        best_position.players[perspective],
        game.search_stats,
    )