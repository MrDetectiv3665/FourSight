"""
Finishing off a won endgame: a two-player alpha-beta search for the
checkmate of a lone king.

When only two players are left and one of them has just a king (dead
pieces do not count) against our queen or rook, the full max^n search is
too shallow to find the way to the mate. The game is then a plain
two-player game, where alpha-beta reaches several plies deeper:

    checkmate of the target        +MATE (the sooner the better)
    stalemate of the target        bad: it gets 20 points and we get none
    anything else                  endgame.mating_bonus: the target's
                                   room shrinking (box), our king coming
                                   up (opposition, the queen a knight's
                                   move away), minus a penalty for every
                                   time the position has been played

The target is the lone king. Searches 1 ply, 2, 3 ... until `seconds`
are up or `max_depth` is reached and returns the best move of the last
depth completed.
"""

import time

from foursight.endgame import mating_bonus
from foursight.pieces import Color, PieceType
from foursight.movegen import PAWN_FORWARD
from foursight.rules import (
    attackers_of,
    generate_all_legal_moves,
    is_in_check,
    is_square_attacked,
)
from foursight.draws import insufficient_material
from foursight.treerules import TURN_ORDER, exact_places, repetition_key
from foursight.zobrist import compute_hash, xor_turn

MATE = 100_000
STALEMATE = 5_000          # what throwing the win away costs
DRAW = 3_000               # a draw by repetition does the same
EVAL_WEIGHT = 100.0        # mating_bonus weight (its scale is ~0-330)
REPEAT_PENALTY = 150.0
POINT_WEIGHT = 1000.0      # per point scored by the first move itself
SAC_VALUE = 30_000         # a rook given up to end the game while first
SAC_MIN_LEAD = 1           # ...needs to be first (points already include what the capture gave)
LOST_MATERIAL = 40_000     # the last mating piece gone with no win to show
CHECK_EVERY = 64

# Promoting a pawn first (no queen or rook yet), see _Search._pawn_eval.
QUEEN_BONUS = 2500.0       # a queen won by promotion (beats any pawn progress)
STEP_BONUS = 120.0         # per step of the lead pawn towards promotion
ESCORT_BONUS = 40.0        # per square closer our king is to the lead pawn
KEEP_AWAY_BONUS = 30.0     # per square farther an enemy king is from it
PAWN_LOST = 2_000.0        # the lead pawn can be taken for nothing


class _Timeout(Exception):
    pass


HEAVY = (PieceType.QUEEN, PieceType.DENOTED_QUEEN, PieceType.ROOK)


def pawn_steps(board, pawn):
    """Moves a pawn still needs to reach its promotion rank."""
    row, col = board._name_to_coords(pawn.square)

    return {Color.RED: 7 - row, Color.YELLOW: row - 6,
            Color.BLUE: 7 - col, Color.GREEN: col - 6}[pawn.color]


def lead_pawn(board, color):
    """The live pawn of `color` closest to promotion, or None."""
    pawns = [p for p in board.pieces_of_color(color)
             if p.type is PieceType.PAWN and not p.zombie]

    return min(pawns, key=lambda p: pawn_steps(board, p), default=None)


def distance(board, a, b):
    r0, c0 = board._name_to_coords(a)
    r1, c1 = board._name_to_coords(b)

    return max(abs(r0 - r1), abs(c0 - c1))


def lone_king_targets(game, me, check_turn=True, promoting=False):
    """The opponents that could be mated, if the position is a mating
    endgame for `me`: it is our turn, we have a queen or rook and EVERY
    opponent has only a king (dead pieces apart). Otherwise None.
    promoting=True also accepts a position with pawns but no queen or rook
    (the pawns are to be promoted first)."""
    if len(game.active_players) < 2 or (check_turn and game.turn != me):
        return None

    board = game.board
    mine = [p for p in board.pieces_of_color(me) if not p.zombie]

    if not any(p.type in HEAVY for p in mine) and not (
        promoting and any(p.type is PieceType.PAWN for p in mine)
    ):
        return None

    targets = []

    for color in game.active_players:
        if color == me:
            continue

        theirs = [p for p in board.pieces_of_color(color) if not p.zombie]

        if len(theirs) != 1 or theirs[0].type is not PieceType.KING:
            return None

        targets.append(color)

    return targets


def lone_king_target(game, me, prefer=None, promoting=False):
    """The lone king to go for: `prefer` while it is still a candidate
    (so the plan does not flip between kings), else the one with the
    smallest room to move, and the best mating_bonus."""
    targets = lone_king_targets(game, me, promoting=promoting)

    if not targets:
        return None

    if prefer in targets:
        return prefer

    if len(targets) == 1:
        return targets[0]

    board = game.board
    pawn = lead_pawn(board, me)

    if pawn is not None and not any(
        p.type in HEAVY for p in board.pieces_of_color(me) if not p.zombie
    ):
        # Promoting first: the king that can get at the pawn is the one.
        return min(targets, key=lambda t: (
            distance(board, board.king_of(t).square, pawn.square),
            TURN_ORDER.index(t),
        ))

    return max(targets, key=lambda t: (
        mating_bonus(game, me, 1.0, targets=[t]),
        -TURN_ORDER.index(t),
    ))


class _Search:
    def __init__(self, game, me, target, deadline):
        self.game, self.me, self.target = game, me, target
        # The other lone kings take no part in the search (their turns are
        # skipped); `_spoils` keeps us from feeding or stalemating them.
        self.others = [c for c in game.active_players
                       if c != me and c != target]
        self.deadline = deadline
        # Pawns but no queen or rook: promote first (see _pawn_eval).
        self.promote = not any(
            p.type in HEAVY and not p.zombie
            for p in game.board.pieces_of_color(me)
        )
        self.nodes = 0
        self.killers = {}
        self.path = {}               # position key -> times on the line being searched

    def _pawn_eval(self, game):
        """No queen or rook yet: how well the lead pawn is on its way."""
        board = game.board
        pawn = lead_pawn(board, self.me)

        if pawn is None:
            return -LOST_MATERIAL

        score = STEP_BONUS * (7 - pawn_steps(board, pawn))
        dr, dc = PAWN_FORWARD[self.me]
        row, col = board._name_to_coords(pawn.square)
        ahead = (row + dr, col + dc)

        if 0 <= ahead[0] < board.SIZE and 0 <= ahead[1] < board.SIZE:
            front = board._coords_to_name(*ahead)
        else:
            front = pawn.square

        king = board.king_of(self.me)
        score += ESCORT_BONUS * (4 - min(distance(board, king.square, front), 4))
        theirs = board.king_of(self.target)
        score += KEEP_AWAY_BONUS * min(
            distance(board, theirs.square, pawn.square), 4
        )

        if is_square_attacked(board, pawn.square, self.target) and not any(
            p is not pawn for p in attackers_of(board, pawn.square, self.me)
        ):
            score -= PAWN_LOST

        return score

    def _evaluate(self, game):
        if self.promote:
            heavy = [p for p in game.board.pieces_of_color(self.me)
                     if p.type in HEAVY and not p.zombie]

            if not heavy:
                return self._pawn_eval(game) - REPEAT_PENALTY * game.rep_counts.get(
                    repetition_key(game, game.board.hash), 0
                )

            bonus = QUEEN_BONUS * len(heavy)
        else:
            bonus = 0.0

        score = bonus + mating_bonus(
            game, self.me, EVAL_WEIGHT, targets=[self.target]
        )
        seen = game.rep_counts.get(
            repetition_key(game, game.board.hash), 0
        )

        return score - REPEAT_PENALTY * seen

    def _hand_over(self, mover):
        """The turn goes to the other of us two (the rest are skipped)."""
        game = self.game
        nxt = self.target if mover == self.me else self.me
        game.board.hash = xor_turn(xor_turn(game.board.hash, game.turn), nxt)
        game.turn = nxt

    def _spoils(self, move):
        """After `move` (made): what does it cost us in the eyes of one of
        the other lone kings (0 = nothing)? Hanging a piece costs the piece
        (all our hope when it is the only one that can win), leaving one of
        them stalemated gives it 20 points."""
        board = self.game.board

        if is_in_check(board, self.target) and not generate_all_legal_moves(
            self.game, self.target
        ):
            return 0                        # the mate is worth more than this

        for other in self.others:
            king = board.king_of(other)

            if king is None:
                continue

            for piece in board.pieces_of_color(self.me):
                if (
                    not piece.zombie and piece.type is not PieceType.KING
                    and is_square_attacked(board, piece.square, other)
                    and not any(p is not piece for p in
                                attackers_of(board, piece.square, self.me))
                ):
                    winners = [p for p in board.pieces_of_color(self.me)
                               if not p.zombie and (p.type in HEAVY
                                                    or p.type is PieceType.PAWN)]

                    return LOST_MATERIAL if winners == [piece] else STALEMATE

            if not is_in_check(board, other) and not generate_all_legal_moves(
                self.game, other
            ):
                return STALEMATE

        return 0

    def value(self, depth, alpha, beta, ply):
        """Score for `me` of the position with game.turn to move."""
        game = self.game
        self.nodes += 1

        if not self.nodes % CHECK_EVERY and time.perf_counter() > self.deadline:
            raise _Timeout

        mover = game.turn

        # The third occurrence of a position is a draw, which throws the
        # mate away: count the ones already played and those on this line.
        key = repetition_key(game, game.board.hash)
        occurrences = game.rep_counts.get(key, 0) + self.path.get(key, 0) + 1

        if occurrences >= 3:
            return -DRAW

        self.path[key] = self.path.get(key, 0) + 1

        try:
            return self._value(depth, alpha, beta, ply, mover)
        finally:
            self.path[key] -= 1

    def _draw_value(self):
        """
        The game ends as a draw (only kings left: the last rook was given
        up). Everyone still in gets draw_points, so the standings stay as
        they are: worth a lot when we are clearly first (a quicker end than
        waiting for the 50-move draw), a loss of the win otherwise.
        """
        game = self.game
        points = dict(game.points)
        lead = None

        for color in game.active_players:
            points[color] = points.get(color, 0) + game.draw_points

        others = [points[c] for c in points if c != self.me]
        lead = points[self.me] - max(others)

        if exact_places(points)[self.me] == 1 and lead >= SAC_MIN_LEAD:
            return SAC_VALUE

        return -LOST_MATERIAL

    def _value(self, depth, alpha, beta, ply, mover):
        game = self.game

        if insufficient_material(game):
            return self._draw_value()

        # At the horizon a position only needs its moves generated when the
        # side to move is in check (it might be mate); otherwise evaluate.
        if depth == 0 and not is_in_check(game.board, mover):
            return self._evaluate(game)

        moves = generate_all_legal_moves(game, mover)

        if not moves:
            if is_in_check(game.board, mover):
                return (MATE - ply) if mover == self.target else -(MATE - ply)

            return -STALEMATE

        if depth == 0:
            return self._evaluate(game)

        maximizing = mover == self.me

        if ply == 0:
            raise AssertionError("use root()")

        best = float("-inf") if maximizing else float("inf")
        killer = self.killers.get(ply)

        if killer is not None:
            moves.sort(key=lambda m: (m.from_square, m.to_square) != killer)

        for move in moves:
            game.make_move(move)

            if maximizing and self.others and self._spoils(move):
                game.undo_move()
                continue

            self._hand_over(mover)

            try:
                score = self.value(depth - 1, alpha, beta, ply + 1)
            finally:
                game.undo_move()

            if maximizing:
                best = max(best, score)
                alpha = max(alpha, best)
            else:
                best = min(best, score)
                beta = min(beta, best)

            if alpha >= beta:
                self.killers[ply] = (move.from_square, move.to_square)
                break

        return best

    def root(self, moves, depth):
        game = self.game
        alpha, scores = float("-inf"), []

        for move in moves:
            before = game.points.get(self.me, 0)
            game.make_move(move)
            gain = game.points.get(self.me, 0) - before

            cost = self._spoils(move) if self.others else 0

            if cost:
                game.undo_move()
                scores.append(-cost)
                continue

            self._hand_over(game.turn)

            try:
                score = self.value(
                    depth - 1, alpha - POINT_WEIGHT * gain, float("inf"), 1
                )
            finally:
                game.undo_move()

            # Points on the move itself (a double check, a capture) count
            # too: the mate is not the only way to score.
            if abs(score) < MATE - 1000:
                score += POINT_WEIGHT * gain

            scores.append(score)
            alpha = max(alpha, score)

        return scores


def mating_move(game, me, seconds=1.5, max_depth=8, prefer=None,
                promoting=False):
    """
    Best move for `me` towards checkmating a lone king, or None when this
    is not a mating endgame. Returns (move, depth reached, nodes).
    """
    target = lone_king_target(game, me, prefer, promoting)

    if target is None:
        return None

    moves = generate_all_legal_moves(game, me)

    if not moves:
        return None

    # A checkmate in one of ANY lone king is taken at once.
    for move in moves:
        game.make_move(move)

        try:
            for color in lone_king_targets(game, me, check_turn=False) or ():
                if is_in_check(game.board, color) and not \
                        generate_all_legal_moves(game, color):
                    mating_move.target = color

                    return move, 1, 0
        finally:
            game.undo_move()

    deadline = time.perf_counter() + seconds
    search = _Search(game, me, target, deadline)
    history = len(game.history)
    saved_turn, saved_hash = game.turn, game.board.hash
    best, reached = moves[0], 0

    try:
        for depth in range(1, max_depth + 1):
            scores = search.root(moves, depth)
            top = max(scores)
            best = next(m for m, s in zip(moves, scores) if s == top)
            reached = depth
            order = sorted(range(len(moves)), key=lambda i: -scores[i])
            moves = [moves[i] for i in order]

            if top >= MATE - depth - 1:
                break                       # a forced mate: no need to look further
    except _Timeout:
        while len(game.history) > history:
            game.undo_move()

        game.turn, game.board.hash = saved_turn, saved_hash

    mating_move.target = target       # for a caller that keeps its plan

    return best, reached, search.nodes
