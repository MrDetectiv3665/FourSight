"""
Bot personalities for the arena. They are opponents with different
"styles", not engines: each looks one move ahead (a make/undo per legal
move) and scores it with a few hand-written rules. Their job is to give
the real engine varied opposition to be measured against.

    vulture   goes after pieces of whoever is in trouble (in check, or
              with pieces hanging), and after undefended pieces
    hunter    goes for the king of one target (the player to its left,
              or the weakest king): checks, mating, squeezing its moves,
              pushing pawns and pieces toward it
    revenant  remembers who has hurt it most and spends the game going
              after that player, ignoring its own safety
    meddler   waits until two other players have been fighting, then
              strikes the one that came off worse; otherwise develops
              quietly and keeps its pieces safe

Every number below is a first guess, not tuned.

All of them are StylePlayer subclasses: choose(match, clock_info) returns
a Decision, ties are broken with a seeded random generator, and they
claim a win when allowed.
"""

import random
from dataclasses import dataclass, field

from foursight.arena import Decision
from foursight.attacks import attacked_squares
from foursight.evaluation import HOME_SQUARES
from foursight.match import TURN_ORDER, move_key
from foursight.pieces import PieceType
from foursight.blunders import discovered_threats, is_unsafe
from foursight.finish import finish_move, stall_move
from foursight.rules import (
    attackers_of,
    generate_all_legal_moves,
    is_in_check,
    is_square_attacked,
)

P = PieceType

# What a piece is worth when asking "how much do I lose if it is taken"
# (kings are never traded this way).
MATERIAL = {
    P.PAWN: 1, P.KNIGHT: 3, P.BISHOP: 5, P.ROOK: 5,
    P.QUEEN: 9, P.DENOTED_QUEEN: 9, P.KING: 0,
}


# -------------------------------------------------------------------
# Shared move analysis
# -------------------------------------------------------------------

@dataclass
class MoveInfo:
    move: object
    mover: object

    # The capture, if it takes a live piece (dead pieces are worth 0).
    victim_color: object = None
    victim_type: object = None
    victim_points: int = 0
    victim_value: int = 0
    victim_undefended: bool = False     # nobody of the victim's color can retake

    # Opponents whose king is attacked by the mover's pieces afterwards.
    checked: tuple = ()

    # Expected loss of the moved piece: its value if the new square is
    # attacked and not defended, a quarter of it if attacked and defended.
    unsafe_cost: float = 0.0

    # Undefended opposing pieces the moved piece attacks afterwards:
    # [(color, value)].
    threats: list = field(default_factory=list)

    # Filled in only when a `watch` color is given.
    watch_moves: int | None = None      # that player's legal moves afterwards
    watch_mated: bool = False


def analyze(match, move, watch=None):
    """
    Everything the styles need to know about one legal move, computed by
    making it and undoing it (the game is unchanged afterwards).
    watch: a color whose number of legal replies is counted too.
    """
    game = match.game
    board = game.board
    me = move.piece.color
    victim = move.captured_piece

    info = MoveInfo(move=move, mover=me)

    if victim is not None and not victim.zombie:
        info.victim_color = victim.color
        info.victim_type = victim.type
        info.victim_points = match.rules.capture_points[victim.type]
        info.victim_value = MATERIAL[victim.type]

    game.make_move(move)

    try:
        piece = move.piece
        square = piece.square
        opponents = [c for c in game.active_players if c != me]

        if info.victim_color is not None:
            info.victim_undefended = not is_square_attacked(
                board, square, info.victim_color
            )

        checked = []

        for color in opponents:
            king = board.king_of(color)

            if king is not None and is_square_attacked(
                board, king.square, me
            ):
                checked.append(color)

        info.checked = tuple(checked)

        value = MATERIAL[piece.type]

        if any(is_square_attacked(board, square, c) for c in opponents):
            defended = is_defended(board, square, me)
            info.unsafe_cost = 0.25 * value if defended else float(value)

        for target in attacked_squares(board, piece):
            other = board.piece_at(target)

            if (
                other is not None
                and other.color in opponents
                and not other.zombie
                and other.type is not P.KING
                and not is_defended(board, target, other.color)
            ):
                info.threats.append((other.color, MATERIAL[other.type]))

        if watch is not None and watch in game.active_players:
            info.watch_moves = len(generate_all_legal_moves(game, watch))
            info.watch_mated = (
                info.watch_moves == 0 and watch in info.checked
            )
    finally:
        game.undo_move()

    return info


def is_defended(board, square, color):
    """
    Could `color` recapture on `square`, which holds a piece of `color`?
    Unlike is_square_attacked this counts every defender, not just the
    pieces that "attack" an enemy-held square.
    """
    occupant = board.piece_at(square)

    return any(p is not occupant for p in attackers_of(board, square, color))


SAFE_KEPT = 4                 # safe moves kept (the best ones)


def drop_unsafe(game, scored):
    """
    Keep only moves that are not plain mistakes (a piece placed where it is
    lost for nothing, a piece left en prise, or a checkmate allowed): the
    best-scored SAFE_KEPT of them, found by looking down the list. When no
    move is safe, the list is left alone. `scored` is [(score, move)].
    """
    kept = []
    before = {}

    for entry in sorted(scored, key=lambda sm: -sm[0]):
        move = entry[1]
        color = move.piece.color

        if color not in before:
            before[color] = discovered_threats(game, color)

        game.make_move(move)

        try:
            unsafe = is_unsafe(game, move, before[color])
        finally:
            game.undo_move()

        if not unsafe:
            kept.append(entry)

            if len(kept) >= SAFE_KEPT:
                break

    return kept or scored


def distance(board, a, b):
    """Chebyshev (king-step) distance between two squares."""
    r0, c0 = board._name_to_coords(a)
    r1, c1 = board._name_to_coords(b)

    return max(abs(r0 - r1), abs(c0 - c1))


def left_of(color, active):
    """The next player in turn order who is still in the game."""
    order = list(TURN_ORDER)
    index = order.index(color)

    for step in range(1, len(order)):
        candidate = order[(index + step) % len(order)]

        if candidate in active:
            return candidate

    return None


# -------------------------------------------------------------------
# Base class
# -------------------------------------------------------------------

class StylePlayer:
    name = "style"
    careful = True       # screen out blunders and allowed mates (choose)

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    # Subclass hooks ---------------------------------------------------

    def begin(self, match):
        """Called once per move, before scoring."""

    def watch(self, match):
        """A color whose replies should be counted for every move."""
        return None

    def score(self, match, info):
        raise NotImplementedError

    # ------------------------------------------------------------------

    def choose(self, match, clock_info):
        if match.worth_claiming(match.turn):
            return Decision("claim_win")

        finishing = finish_move(self, match)

        if finishing is None:
            finishing = stall_move(self, match, clock_info)

        if finishing is not None:
            return Decision(finishing)

        self.begin(match)

        watch = self.watch(match)
        moves = sorted(match.legal_moves(), key=move_key)

        scored = [
            (self.score(match, analyze(match, move, watch)), move)
            for move in moves
        ]

        if self.careful:
            scored = drop_unsafe(match.game, scored)

        best = max(score for score, _ in scored)
        pool = [m for score, m in scored if score >= best - 1e-9]

        return Decision(self.rng.choice(pool))


# -------------------------------------------------------------------
# vulture
# -------------------------------------------------------------------

class Vulture(StylePlayer):
    """
    Takes what other players have left hanging, most of all from a
    player that is in trouble. "In trouble" for each other player:
    in check (+2), checked by two players at once (+1 more), and +0.5 for
    each piece that is attacked and undefended (at most +2).
    """

    name = "vulture"

    def __init__(self, seed=0):
        super().__init__(seed)
        self.distress = {}

    def begin(self, match):
        board = match.game.board
        me = match.turn
        others = [c for c in match.game.active_players if c != me]
        self.distress = {}

        for color in others:
            d = 0.0
            king = board.king_of(color)

            if king is not None and is_in_check(board, color):
                d += 2
                attackers = sum(
                    1 for c in others
                    if c != color and is_square_attacked(board, king.square, c)
                )

                if attackers + (
                    1 if is_square_attacked(board, king.square, me) else 0
                ) >= 2:
                    d += 1

            hanging = 0

            for piece in board.pieces_of_color(color):
                if piece.zombie or piece.type is P.KING:
                    continue

                if any(
                    is_square_attacked(board, piece.square, c)
                    for c in match.game.active_players if c != color
                ) and not is_square_attacked(board, piece.square, color):
                    hanging += 1

            d += min(2.0, 0.5 * hanging)
            self.distress[color] = d

    def score(self, match, info):
        s = 0.0

        if info.victim_color is not None:
            d = self.distress.get(info.victim_color, 0.0)

            s += info.victim_points * (1 + 2 * d)

            if info.victim_undefended:
                s += 2 + 0.5 * info.victim_value

        for color, value in info.threats:
            s += 0.3 * value * (1 + self.distress.get(color, 0.0))

        return s - info.unsafe_cost


# -------------------------------------------------------------------
# hunter
# -------------------------------------------------------------------

class Hunter(StylePlayer):
    """
    Hunts one king. target="left": the next player in turn order that is
    still in the game; target="weakest": the player with the fewest legal
    moves. Rewards checks (more for several kings), a mate on the target
    (a lot), cutting down the target's legal moves, and moving pawns and
    pieces closer to the target's king. Accepts risk to its own pieces.
    """

    name = "hunter"

    def __init__(self, seed=0, target="left"):
        super().__init__(seed)
        self.mode = target
        self.target = None
        self.target_moves = 0

    def begin(self, match):
        game = match.game
        me = match.turn
        others = [c for c in game.active_players if c != me]
        self.target = None

        if not others:
            return

        if self.mode == "weakest":
            self.target = min(
                others,
                key=lambda c: (len(generate_all_legal_moves(game, c)),
                               TURN_ORDER.index(c)),
            )
        else:
            self.target = left_of(me, game.active_players)

        self.target_moves = len(generate_all_legal_moves(game, self.target))

    def watch(self, match):
        return self.target

    def score(self, match, info):
        target = self.target
        board = match.game.board
        s = 0.0

        if target is None:
            return float(info.victim_points)

        if target in info.checked:
            s += 6

            if info.watch_mated:
                s += 100

        s += 3 * max(0, len(info.checked) - 1)

        if info.watch_moves is not None:
            s += 0.5 * (self.target_moves - info.watch_moves)

        king = board.king_of(target)

        if king is not None:
            piece = info.move.piece
            weight = {
                P.PAWN: 0.5, P.KNIGHT: 0.3, P.BISHOP: 0.4,
                P.ROOK: 0.6, P.QUEEN: 0.6, P.DENOTED_QUEEN: 0.6,
            }.get(piece.type, 0.0)

            s += weight * (
                distance(board, info.move.from_square, king.square)
                - distance(board, info.move.to_square, king.square)
            )

        s += info.victim_points * (2.0 if info.victim_color == target else 0.5)

        return s - 0.5 * info.unsafe_cost


# -------------------------------------------------------------------
# revenant
# -------------------------------------------------------------------

class Revenant(StylePlayer):
    """
    Keeps a tally of the harm each player has done to it (points of its
    pieces captured, plus the points they scored by checking it together
    with another king), then goes after the worst offender for the rest of
    the game, taking its pieces, checking it and attacking its loose
    pieces, whatever that costs. With nobody to blame yet it simply
    takes the most valuable capture.
    """

    name = "revenant"

    def __init__(self, seed=0):
        super().__init__(seed)
        self.harm = {}
        self.target = None
        self._seen = 0

    def begin(self, match):
        me = match.turn

        if self._seen > len(match.events):       # a new game
            self.harm = {}
            self._seen = 0

        for event in match.events[self._seen:]:
            if event.player is None or event.player == me:
                continue

            if event.kind == "capture" and event.victim == me:
                self.harm[event.player] = (
                    self.harm.get(event.player, 0) + event.points
                )
            elif event.kind == "multi_check" and me.name in event.detail:
                self.harm[event.player] = (
                    self.harm.get(event.player, 0) + max(1, event.points)
                )

        self._seen = len(match.events)

        candidates = {
            c: h for c, h in self.harm.items()
            if c in match.game.active_players and h > 0
        }

        self.target = (
            max(candidates, key=lambda c: (candidates[c], -TURN_ORDER.index(c)))
            if candidates else None
        )

    def watch(self, match):
        return self.target

    def score(self, match, info):
        target = self.target

        if target is None:
            return float(info.victim_points)

        s = 0.0

        if info.victim_color == target:
            s += 3 * info.victim_points + 2
        else:
            s += 0.2 * info.victim_points

        if target in info.checked:
            s += 5

            if info.watch_mated:
                s += 50

        s += 0.6 * sum(v for c, v in info.threats if c == target)

        return s            # its own pieces' safety is ignored on purpose


# -------------------------------------------------------------------
# meddler
# -------------------------------------------------------------------

class Meddler(StylePlayer):
    """
    Looks at the last `window` plies. Two other players who have traded
    captures are "engaged"; the one that lost more points than it gained
    is the weakened party (a king in check counts as +2 weaker). The
    meddler strikes the weakened players' pieces and attacks their loose
    ones, and otherwise develops knights and bishops and keeps its own
    pieces safe.
    """

    name = "meddler"

    def __init__(self, seed=0, window=16):
        super().__init__(seed)
        self.window = window
        self.weak = {}

    def begin(self, match):
        me = match.turn
        board = match.game.board
        active = match.game.active_players
        net_loss = {}
        engaged = set()

        for event in match.events:
            if (
                event.kind != "capture"
                or event.ply < match.ply - self.window
                or event.player is None
                or event.victim is None
                or me in (event.player, event.victim)
            ):
                continue

            engaged.update((event.player, event.victim))
            net_loss[event.victim] = net_loss.get(event.victim, 0) + event.points
            net_loss[event.player] = net_loss.get(event.player, 0) - event.points

        self.weak = {}

        for color in active:
            if color == me:
                continue

            w = net_loss.get(color, 0) if color in engaged else 0

            if board.king_of(color) is not None and is_in_check(board, color):
                w += 2

            if w > 0:
                self.weak[color] = float(w)

    def score(self, match, info):
        s = 0.0
        factor = 0.0

        if info.victim_color is not None:
            w = self.weak.get(info.victim_color, 0.0)

            if w > 0:
                factor = 1 + min(w, 6) / 2
            elif info.victim_undefended:
                factor = 0.8
            else:
                factor = 0.3

            s += info.victim_points * factor

        for color, value in info.threats:
            w = self.weak.get(color, 0.0)

            if w > 0:
                s += 0.5 * value * (1 + min(w, 6) / 2)

        piece = info.move.piece

        if (
            piece.type in (P.KNIGHT, P.BISHOP)
            and info.move.from_square in HOME_SQUARES[info.mover]
            and info.move.to_square not in HOME_SQUARES[info.mover]
        ):
            s += 0.5

        return s - info.unsafe_cost


STYLES = {
    "vulture": Vulture,
    "hunter": Hunter,
    "revenant": Revenant,
    "meddler": Meddler,
}
