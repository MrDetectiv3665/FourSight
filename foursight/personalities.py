"""
A large set of bot personalities for the arena, built from one shared
move-evaluation system instead of one hand-written bot each.

Every personality is a PROFILE: a table of weights over move features.
The bot looks at each legal move (one make/undo), computes the features
and picks the move with the highest weighted sum (ties by a seeded random
choice). Some personalities change their profile during the game
(phase, chameleon, snowball ...): they compute a profile from the
situation every move.

Move features (all measured after the move unless noted):
    capture        points of the piece taken (promoted queen 1)
    mat            material value of the piece taken (P1 N3 B5 R5 Q9)
    loose          the taken piece could not be retaken
    safe_cap       capture points, only if the moved piece is safe
    cap_small      taking a pawn or minor piece
    big_cap        taking a piece worth 5 or more
    risk           how much the moved piece stands to lose (negative weight
                   = cautious, positive = reckless)
    bad_trade      a capture where the moved piece stands to lose more
    trade          a capture where the moved piece can be retaken
    escape         value of a piece that was attacked and loose and is now safe
    exposure       total value of my pieces an opponent could win next move
    worst          the single biggest such loss
    king_exposure  squares around my king that opponents attack
    king_room      safe squares around my king
    loose_own      my undefended pieces      defended   my defended pieces
    develop        knight/bishop leaves its home square
    center         moves the piece toward the centre   king_center  same, king
    push           pawn steps forward       promote   promotion
    reach          squares the moved piece attacks
    pressure       value of enemy pieces the moved piece attacks
    fork           enemy pieces (3+) attacked at once, if two or more
    check_any      kings left in check       multi   two or more kings at once
    safe_check     check_any, only if the moved piece is safe
    discovered     checks given by a piece other than the one that moved
    mate_any       a checkmate
    incursion      moves into an opponent's half
    provoke        more attacks between the OTHER players afterwards
    stale          the piece has not moved for a while
    mirror         looks like the strongest opponent's last move
    combo          several objectives achieved at once
    opens          squares my other rooks/bishops/queens gain by this move
                   (it opens a file, diagonal or lane for them)
    safe_threat    value of loose enemy pieces newly attacked by a quiet,
                   safe move (a threat the others may overlook)

Role features (a weight for each ROLE a victim player has):
    capture check mate threat approach loose
Roles: any left leader weakest chaser above below losing aggressor
provoker skirm distressed grudge hitter fewest target ally favored
(and "z": scaled by how far above the average opponent the player is).

Every number is a first guess, not tuned. The names are shortened
versions of the personalities in the notes this came from.
"""

import math
import json
import os
import random
from dataclasses import dataclass, field

from foursight.arena import Decision
from foursight.attacks import attacked_squares
from foursight.evaluation import HOME_SQUARES
from foursight.match import TURN_ORDER, move_key
from foursight.pieces import Color, PieceType
from foursight.placement import PlacementParams, strengths_of
from foursight.rules import (
    attackers_of,
    generate_all_legal_moves,
    is_in_check,
    is_square_attacked,
)
from foursight import traits
from foursight.finish import finish_move, stall_move
from foursight.styles import (
    MATERIAL, distance, drop_unsafe, is_defended, left_of,
)

P = PieceType

START_MATERIAL = 43          # 8 pawns, 2 knights, 2 bishops, 2 rooks, queen
START_PIECES = 16

MINORS = (P.KNIGHT, P.BISHOP)
HEAVY_APPROACH = {
    P.PAWN: 0.5, P.KNIGHT: 0.3, P.BISHOP: 0.4,
    P.ROOK: 0.6, P.QUEEN: 0.6, P.DENOTED_QUEEN: 0.6,
}

NEED_EXPOSURE = {"exposure", "worst"}
NEED_KING = {"king_exposure", "king_room"}
NEED_LOOSE = {"loose_own", "defended"}
NEED_FRICTION = {"provoke"}
NEED_LANES = {"opens"}
SLIDERS = (PieceType.ROOK, PieceType.BISHOP, PieceType.QUEEN,
           PieceType.DENOTED_QUEEN)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# -------------------------------------------------------------------
# Profiles
# -------------------------------------------------------------------

@dataclass
class Profile:
    w: dict = field(default_factory=dict)         # feature -> weight
    roles: dict = field(default_factory=dict)     # role -> {feature: weight}
    noise: float = 0.0                            # random jitter on scores

    def needs(self):
        keys = set(self.w)
        need = set()

        if keys & NEED_EXPOSURE:
            need.add("exposure")
        if keys & NEED_KING:
            need.add("king")
        if keys & NEED_LOOSE:
            need.add("loose")
        if keys & NEED_FRICTION:
            need.add("friction")
        if "mirror" in keys:
            need.add("mirror")
        if keys & NEED_LANES:
            need.add("lanes")

        return need


def blend(a, b, t):
    """Profile that is (1-t) of `a` plus t of `b`."""
    def mix(x, y):
        keys = set(x) | set(y)
        return {k: (1 - t) * x.get(k, 0.0) + t * y.get(k, 0.0) for k in keys}

    roles = {
        role: mix(a.roles.get(role, {}), b.roles.get(role, {}))
        for role in set(a.roles) | set(b.roles)
    }

    return Profile(mix(a.w, b.w), roles, (1 - t) * a.noise + t * b.noise)


def prof(w=None, roles=None, noise=0.0):
    return Profile(dict(w or {}), {r: dict(v) for r, v in (roles or {}).items()},
                   noise)


# A few shared building blocks.
HUNT = {"capture": 2.5, "check": 3.0, "threat": 1.0, "approach": 0.5,
        "mate": 40.0, "loose": 1.0}
SPARE = {"capture": -2.0, "check": -4.0, "threat": -1.0, "approach": -0.3}

NORMAL = prof({"capture": 1.0, "risk": -0.8, "loose": 1.0, "develop": 0.3,
               "exposure": -0.3})
TURTLE = prof({"defended": 0.6, "loose_own": -1.0, "king_exposure": -1.0,
               "develop": 0.5, "risk": -1.5, "safe_cap": 1.0,
               "exposure": -0.6})
BERSERK = prof({"capture": 2.5, "loose": 0.5, "risk": -0.1, "check_any": 2.0,
                "pressure": 0.6, "multi": 3.0})
RECKLESS = prof({"capture": 2.0, "check_any": 2.0, "risk": 0.8,
                 "pressure": 0.5}, noise=1.0)
GAMBLER = prof({"risk": 0.8, "capture": 1.5, "check_any": 1.0}, noise=2.5)


# -------------------------------------------------------------------
# Move analysis
# -------------------------------------------------------------------

@dataclass
class Info:
    move: object
    mover: Color
    victim_color: Color | None = None
    victim_type: object = None
    victim_points: int = 0
    victim_value: int = 0
    victim_undefended: bool = False
    checked: tuple = ()
    direct: tuple = ()
    mated: tuple = ()
    unsafe_cost: float = 0.0
    threats: list = field(default_factory=list)       # [(color, value)]
    reach: int = 0
    pressure: int = 0
    forks: int = 0
    escape: float = 0.0
    develop: bool = False
    center_gain: float = 0.0
    push: int = 0
    promote: bool = False
    incursion: bool = False
    total_loss: float = 0.0
    worst_loss: float = 0.0
    king_exposure: int = 0
    king_room: int = 0
    loose_own: int = 0
    defended_own: int = 0
    friction: int = 0
    opens: int = 0


def slider_reach(board, color, skip=None):
    """Squares attacked by `color`'s rooks, bishops and queens (not `skip`)."""
    return sum(
        len(attacked_squares(board, p)) for p in board.pieces_of_color(color)
        if p.type in SLIDERS and not p.zombie and p is not skip
    )


def zone(board, square):
    """(color whose edge is nearest, distance to it), or (None, d) in the
    exact middle."""
    r, c = board._name_to_coords(square)
    edges = {
        Color.RED: r, Color.YELLOW: 13 - r,
        Color.BLUE: c, Color.GREEN: 13 - c,
    }
    nearest = min(edges.values())
    owners = [k for k, v in edges.items() if v == nearest]

    return (owners[0] if len(owners) == 1 else None), nearest


def centrality(board, square):
    r, c = board._name_to_coords(square)

    return -max(abs(r - 6.5), abs(c - 6.5))


def pawn_progress(piece, a, b, board):
    r0, c0 = board._name_to_coords(a)
    r1, c1 = board._name_to_coords(b)

    return {
        Color.RED: r1 - r0, Color.YELLOW: r0 - r1,
        Color.BLUE: c1 - c0, Color.GREEN: c0 - c1,
    }[piece.color]


def friction_of(board, others, active):
    """Number of pieces of one non-me player attacked by another non-me
    player (a measure of how much the other players are fighting)."""
    attacked = {}

    for color in others:
        squares = set()

        for piece in board.pieces_of_color(color):
            if not piece.zombie:
                squares.update(attacked_squares(board, piece))

        attacked[color] = squares

    count = 0

    for color in others:
        for piece in board.pieces_of_color(color):
            if piece.zombie or piece.type is P.KING:
                continue

            if any(piece.square in attacked[o] for o in others if o != color):
                count += 1

    return count


def analyze_full(match, move, need=frozenset(), ctx=None):
    game = match.game
    board = game.board
    me = move.piece.color
    victim = move.captured_piece
    piece = move.piece
    opponents = [c for c in game.active_players if c != me]
    info = Info(move=move, mover=me)

    if victim is not None and not victim.zombie:
        info.victim_color = victim.color
        info.victim_type = victim.type
        info.victim_points = match.rules.capture_points[victim.type]
        info.victim_value = MATERIAL[victim.type]

    value = MATERIAL[piece.type]
    from_attacked = any(
        is_square_attacked(board, move.from_square, c) for c in opponents
    )
    from_loose = from_attacked and not is_defended(
        board, move.from_square, me
    )

    info.develop = (
        piece.type in MINORS
        and move.from_square in HOME_SQUARES[me]
        and move.to_square not in HOME_SQUARES[me]
    )
    info.center_gain = (
        centrality(board, move.to_square) - centrality(board, move.from_square)
    )

    if piece.type is P.PAWN:
        info.push = max(0, pawn_progress(piece, move.from_square,
                                         move.to_square, board))

    info.promote = move.promotion is not None

    lanes_before = (
        slider_reach(board, me, piece) if "lanes" in need else 0
    )

    z_to, depth = zone(board, move.to_square)
    z_from, _ = zone(board, move.from_square)
    info.incursion = z_to in opponents and depth <= 5 and z_to != z_from

    game.make_move(move)

    try:
        square = piece.square

        if info.victim_color is not None:
            info.victim_undefended = not is_square_attacked(
                board, square, info.victim_color
            )

        checked, direct = [], []
        reach_set = attacked_squares(board, piece)
        info.reach = len(reach_set)

        for color in opponents:
            king = board.king_of(color)

            if king is not None and is_square_attacked(board, king.square, me):
                checked.append(color)

                if king.square in reach_set:
                    direct.append(color)

        info.checked, info.direct = tuple(checked), tuple(direct)

        mated = []

        for color in checked:
            if not generate_all_legal_moves(game, color):
                mated.append(color)

        info.mated = tuple(mated)

        if any(is_square_attacked(board, square, c) for c in opponents):
            defended = is_defended(board, square, me)
            info.unsafe_cost = 0.25 * value if defended else float(value)

        if from_loose and info.unsafe_cost == 0 and piece.type is not P.KING:
            info.escape = float(value)

        forks = 0

        for target in reach_set:
            other = board.piece_at(target)

            if (
                other is None or other.zombie
                or other.color not in opponents
                or other.type is P.KING
            ):
                continue

            v = MATERIAL[other.type]
            info.pressure += v

            if v >= 3:
                forks += 1

            if not is_square_attacked(board, target, other.color):
                info.threats.append((other.color, v))

        info.forks = forks if forks >= 2 else 0

        if "exposure" in need:
            lowest = {}

            for color in opponents:
                for enemy in board.pieces_of_color(color):
                    if enemy.zombie:
                        continue

                    ev = MATERIAL[enemy.type] or 4

                    for target in attacked_squares(board, enemy):
                        mine = board.piece_at(target)

                        if (
                            mine is not None and mine.color is me
                            and not mine.zombie and mine.type is not P.KING
                        ):
                            lowest[target] = min(lowest.get(target, 99), ev)

            for target, cheapest in lowest.items():
                v = MATERIAL[board.piece_at(target).type]

                if is_square_attacked(board, target, me):
                    loss = max(0, v - cheapest)
                else:
                    loss = v

                info.total_loss += loss
                info.worst_loss = max(info.worst_loss, loss)

        if "king" in need:
            king = board.king_of(me)

            if king is not None:
                kr, kc = board._name_to_coords(king.square)

                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == dc == 0:
                            continue

                        r, c = kr + dr, kc + dc

                        if not (0 <= r < 14 and 0 <= c < 14):
                            continue

                        name = board._coords_to_name(r, c)

                        if not board.is_playable_square(name):
                            continue

                        hit = any(is_square_attacked(board, name, o)
                                  for o in opponents)

                        info.king_exposure += hit

                        occupant = board.piece_at(name)

                        if not hit and (occupant is None or occupant.color != me):
                            info.king_room += 1

        if "loose" in need:
            for mine in board.pieces_of_color(me):
                if mine.zombie or mine.type is P.KING:
                    continue

                if is_defended(board, mine.square, me):
                    info.defended_own += 1
                else:
                    info.loose_own += 1

        if "friction" in need:
            info.friction = friction_of(board, opponents, game.active_players)

        if "lanes" in need:
            info.opens = max(0, slider_reach(board, me, piece) - lanes_before)
    finally:
        game.undo_move()

    return info


# -------------------------------------------------------------------
# Situation
# -------------------------------------------------------------------

class Context:
    """What the personalities look at: standings, who is fighting whom,
    who threatens me, and the roles that follow from them."""

    def __init__(self, match, window=24):
        game = match.game
        board = game.board
        me = match.turn

        self.match = match
        self.me = me
        self.active = list(game.active_players)
        self.others = [c for c in self.active if c != me]

        game.points = dict(match.points)
        self.strength = strengths_of(game, PlacementParams())
        others = self.others

        self.mean_others = (
            sum(self.strength[c] for c in others) / len(others)
            if others else 0.0
        )

        order = sorted(others, key=lambda c: (-self.strength[c],
                                              TURN_ORDER.index(c)))
        self.leader = order[0] if order else None
        self.chaser = order[1] if len(order) > 1 else None
        self.weakest = order[-1] if order else None
        stronger = [c for c in order if self.strength[c] > self.strength[me]]
        weaker = [c for c in order if self.strength[c] < self.strength[me]]
        self.above = stronger[-1] if stronger else None
        self.below = weaker[0] if weaker else None
        self.is_leader = not stronger
        self.is_last = not weaker
        self.lead = (
            self.strength[me] - self.strength[self.leader]
            if self.leader else 0.0
        )

        live = [p for p in board.pieces() if not p.zombie]
        self.live_count = len(live)
        self.captured_fraction = clamp(1 - len(live) / (4 * START_PIECES))
        self.others_material = sum(
            MATERIAL[p.type] for p in live if p.color in others
        )
        self.material = {
            c: sum(MATERIAL[p.type] for p in live if p.color is c)
            for c in self.active
        }

        lost, gained, aggression, harm = {}, {}, {}, {}
        self.last_hitter = None
        self.leader_hurt_by = {}

        for e in match.events:
            if e.kind == "capture" and e.player is not None:
                lost[e.victim] = lost.get(e.victim, 0) + e.points
                gained[e.player] = gained.get(e.player, 0) + e.points

                if e.ply >= match.ply - window:
                    aggression[e.player] = aggression.get(e.player, 0) + e.points

                if e.victim == me and e.player != me:
                    harm[e.player] = harm.get(e.player, 0) + e.points
                    self.last_hitter = e.player
            elif e.kind == "multi_check" and e.player is not None:
                if e.ply >= match.ply - window:
                    aggression[e.player] = aggression.get(e.player, 0) + 3

                if me.name in e.detail and e.player != me:
                    harm[e.player] = harm.get(e.player, 0) + max(1, e.points)
                    self.last_hitter = e.player

        self.lost, self.gained = lost, gained
        self.aggression, self.harm = aggression, harm

        # skirmishes between two other players
        net, engaged = {}, set()

        for e in match.events:
            if (
                e.kind == "capture" and e.player is not None
                and e.ply >= match.ply - window
                and me not in (e.player, e.victim)
            ):
                engaged.update((e.player, e.victim))
                net[e.victim] = net.get(e.victim, 0) + e.points
                net[e.player] = net.get(e.player, 0) - e.points

        self.skirm = {c: float(net[c]) for c in others
                      if c in engaged and net.get(c, 0) > 0}
        self.engaged = engaged & set(others)

        # threats against me, now
        self.threat_on_me = {}

        for c in others:
            total = 0.0
            king = board.king_of(me)

            if king is not None and is_square_attacked(board, king.square, c):
                total += 5

            for mine in board.pieces_of_color(me):
                if mine.zombie or mine.type is P.KING:
                    continue

                if (
                    is_square_attacked(board, mine.square, c)
                    and not is_defended(board, mine.square, me)
                ):
                    total += MATERIAL[mine.type]

            self.threat_on_me[c] = total

        self.me_in_check = is_in_check(board, me)

        # distress (as for the vulture): in check, or pieces hanging
        self.distress = {}

        for c in others:
            d = 2.0 if (board.king_of(c) and is_in_check(board, c)) else 0.0
            hanging = 0

            for p in board.pieces_of_color(c):
                if p.zombie or p.type is P.KING:
                    continue

                if (
                    any(is_square_attacked(board, p.square, o)
                        for o in self.active if o != c)
                    and not is_defended(board, p.square, c)
                ):
                    hanging += 1

            self.distress[c] = d + min(2.0, 0.5 * hanging)

        self.pieces_of = {
            c: sum(1 for p in board.pieces_of_color(c) if not p.zombie)
            for c in others
        }

        self.friction0 = None
        self._build_roles()

    def _build_roles(self):
        roles = {c: {"any"} for c in self.others}

        def add(color, role):
            if color in roles:
                roles[color].add(role)

        add(left_of(self.me, self.active), "left")
        add(self.leader, "leader")
        add(self.weakest, "weakest")
        add(self.chaser, "chaser")
        add(self.above, "above")
        add(self.below, "below")

        for c in self.others:
            if self.lost.get(c, 0) - self.gained.get(c, 0) > 0:
                add(c, "losing")

            if self.threat_on_me.get(c, 0) > 0:
                add(c, "provoker")

            if c in self.skirm:
                add(c, "skirm")

            if self.distress.get(c, 0) > 0:
                add(c, "distressed")

        if self.aggression:
            top = max(self.others, key=lambda c: (self.aggression.get(c, 0),
                                                  -TURN_ORDER.index(c)),
                      default=None)

            if top is not None and self.aggression.get(top, 0) > 0:
                add(top, "aggressor")

        if self.harm:
            worst = max(self.others, key=lambda c: (self.harm.get(c, 0),
                                                    -TURN_ORDER.index(c)),
                        default=None)

            if worst is not None and self.harm.get(worst, 0) > 0:
                add(worst, "grudge")

        add(self.last_hitter, "hitter")

        if self.others:
            add(min(self.others, key=lambda c: (self.pieces_of[c],
                                                TURN_ORDER.index(c))),
                "fewest")

        self.roles = roles

    def add_role(self, color, role):
        if color in self.roles:
            self.roles[color].add(role)

    def z(self, color):
        return clamp((self.strength[color] - self.mean_others) / 10, -2, 2)

    @property
    def endgame(self):
        return len(self.active) <= 2 or self.captured_fraction > 0.6

    def mirror_text(self):
        """The last move text of the strongest opponent."""
        if self.leader is None:
            return None

        for color, text in reversed(self.match.notation):
            if color == self.leader and text not in ("R", "T", "S", "#"):
                return text

        return None


# -------------------------------------------------------------------
# Scoring and the bot
# -------------------------------------------------------------------

def text_features(text):
    letter = text[0] if text[:1].isupper() and text[:1] != "O" else "P"

    if letter == "D":
        letter = "Q"

    return letter, "x" in text, "+" in text


TUNING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "style_tuning.json")


def load_tuning(path=TUNING_FILE):
    """{bot name: {weight name: factor}} from tools/tune_styles.py."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


TUNING = load_tuning()


def tuned(profile, factors):
    """`profile` with its weights (also those of its roles) multiplied by
    `factors` ({weight name: factor}); weights not named stay as they are."""
    if not factors:
        return profile

    def scale(weights):
        return {k: v * factors.get(k, 1.0) for k, v in weights.items()}

    return Profile(
        scale(profile.w),
        {role: scale(w) for role, w in profile.roles.items()},
        profile.noise,
    )


class ProfileBot:
    name = "profile"
    tuning = None        # {weight: factor} replacing the file's, for the tuner

    careful = True       # screen out blunders and allowed mates (see choose)

    traits = ()          # hidden secondary traits (foursight/traits.py)

    # A quiet move that puts a piece straight back where it came from
    # (within BACKTRACK_PLIES plies) loses this many points of score. Off
    # (0) unless the spec asks for it: "usurper:nb" (see botspecs).
    backtrack_penalty = 0.0
    BACKTRACK_PLIES = 16

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.moved = {}              # piece id -> ply it last moved
        self.came_from = {}          # piece id -> (square it left, ply)
        self.seen_weights = set()    # weight names used so far (the tuner)

    # hooks ---------------------------------------------------------------

    def assign(self, ctx):
        """Add roles that depend on this personality's own memory."""

    def profile(self, ctx):
        raise NotImplementedError

    def select(self, scored):
        best = max(s for s, _ in scored)
        pool = [m for s, m in scored if s >= best - 1e-9]

        return self.rng.choice(pool)

    # ----------------------------------------------------------------------

    def choose(self, match, clock_info):
        if match.worth_claiming(match.turn):
            return Decision("claim_win")

        finishing = finish_move(self, match)

        if finishing is None:
            finishing = stall_move(self, match, clock_info)

        if finishing is not None:
            return Decision(finishing)

        ctx = Context(match)

        if self.traits:
            traits.before_assign(self, ctx)

        self.assign(ctx)

        if self.traits:
            traits.add_roles(self, ctx)

        profile = self.profile(ctx)
        self.seen_weights.update(profile.w)

        for role_weights in profile.roles.values():
            self.seen_weights.update(role_weights)

        profile = tuned(
            profile, TUNING.get(self.name) if self.tuning is None
            else self.tuning
        )

        if self.traits:
            profile = traits.shape(self, ctx, profile)

        need = profile.needs()

        if "friction" in need:
            ctx.friction0 = friction_of(
                match.game.board, ctx.others, ctx.active
            )

        mirror = None

        if "mirror" in need:
            text = ctx.mirror_text()
            mirror = text_features(text) if text else None

        moves = sorted(match.legal_moves(), key=move_key)
        scored = []

        for move in moves:
            info = analyze_full(match, move, need, ctx)
            s = self.score(ctx, profile, info, mirror)

            if profile.noise:
                s += self.rng.uniform(-profile.noise, profile.noise)

            if self.backtrack_penalty and self._is_backtrack(match, move):
                s -= self.backtrack_penalty

            scored.append((s, move))

        if self.careful:
            scored = drop_unsafe(match.game, scored)

        move = self.select(scored)
        self.moved[move.piece.id] = match.ply
        self.came_from[move.piece.id] = (move.from_square, match.ply)

        return Decision(move)

    def _is_backtrack(self, match, move):
        """A quiet move straight back to the square the piece left a
        moment ago (captures, checks and promotions are never penalised)."""
        if move.captured_piece is not None or move.promotion is not None:
            return False

        seen = self.came_from.get(move.piece.id)

        if seen is None or seen[0] != move.to_square:
            return False

        return match.ply - seen[1] <= self.BACKTRACK_PLIES

    def score(self, ctx, profile, info, mirror=None):
        w = profile.w
        g = w.get
        board = ctx.match.game.board
        s = 0.0
        safe = info.unsafe_cost == 0
        victim_type = info.victim_type

        s += g("capture", 0) * info.victim_points
        s += g("mat", 0) * info.victim_value

        if info.victim_color is not None:
            if info.victim_undefended:
                s += g("loose", 0) * (2 + 0.5 * info.victim_value)

            if safe:
                s += g("safe_cap", 0) * info.victim_points

            if victim_type in (P.PAWN, P.KNIGHT, P.BISHOP):
                s += g("cap_small", 0) * 3

            if info.victim_points >= 5:
                s += g("big_cap", 0)

            if info.unsafe_cost > info.victim_value:
                s += g("bad_trade", 0) * (info.unsafe_cost - info.victim_value)

            if info.unsafe_cost > 0:
                s += g("trade", 0)

        s += g("risk", 0) * info.unsafe_cost
        s += g("escape", 0) * info.escape
        s += g("exposure", 0) * info.total_loss
        s += g("worst", 0) * info.worst_loss
        s += g("king_exposure", 0) * info.king_exposure
        s += g("king_room", 0) * info.king_room
        s += g("loose_own", 0) * info.loose_own
        s += g("defended", 0) * info.defended_own
        s += g("develop", 0) * info.develop
        s += g("center", 0) * info.center_gain
        s += g("push", 0) * info.push
        s += g("promote", 0) * info.promote
        s += g("reach", 0) * info.reach
        s += g("pressure", 0) * info.pressure
        s += g("fork", 0) * info.forks
        s += g("incursion", 0) * info.incursion
        s += g("opens", 0) * info.opens

        if info.victim_color is None and safe and "safe_threat" in w:
            s += g("safe_threat", 0) * sum(v for _, v in info.threats)

        if info.move.piece.type is P.KING:
            s += g("king_center", 0) * info.center_gain

        n_checked = len(info.checked)
        s += g("check_any", 0) * n_checked
        s += g("multi", 0) * (1 if n_checked >= 2 else 0)

        if safe:
            s += g("safe_check", 0) * n_checked

        s += g("discovered", 0) * len(set(info.checked) - set(info.direct))
        s += g("mate_any", 0) * len(info.mated)

        if "provoke" in w and ctx.friction0 is not None:
            s += g("provoke", 0) * (info.friction - ctx.friction0)

        if "stale" in w:
            age = ctx.match.ply - self.moved.get(info.move.piece.id, -40)
            s += g("stale", 0) * min(age, 40) / 20

        if mirror is not None and "mirror" in w:
            letter = (
                "Q" if info.move.piece.type is P.DENOTED_QUEEN
                else {P.PAWN: "P", P.KNIGHT: "N", P.BISHOP: "B", P.ROOK: "R",
                      P.QUEEN: "Q", P.KING: "K"}[info.move.piece.type]
            )
            m_letter, m_capture, m_check = mirror
            s += g("mirror", 0) * (
                (letter == m_letter)
                + (m_capture and info.victim_color is not None)
                + (m_check and n_checked > 0)
            )

        if "combo" in w:
            objectives = sum([
                info.victim_points > 0, n_checked > 0, bool(info.threats),
                bool(info.develop), info.center_gain > 0, info.escape > 0,
                info.push > 0,
            ])
            s += g("combo", 0) * max(0, objectives - 1)

        # role-based terms
        king_cache = {}

        for color in ctx.others:
            role_w = {}

            for role in ctx.roles.get(color, ()):
                for feature, weight in profile.roles.get(role, {}).items():
                    role_w[feature] = role_w.get(feature, 0.0) + weight

            if "z" in profile.roles:
                for feature, weight in profile.roles["z"].items():
                    role_w[feature] = (
                        role_w.get(feature, 0.0) + weight * ctx.z(color)
                    )

            if not role_w:
                continue

            if info.victim_color == color:
                s += role_w.get("capture", 0) * info.victim_points

                if info.victim_undefended:
                    s += role_w.get("loose", 0) * (1 + info.victim_value / 2)

            if color in info.checked:
                s += role_w.get("check", 0)

            if color in info.mated:
                s += role_w.get("mate", 0)

            s += role_w.get("threat", 0) * sum(
                v for c, v in info.threats if c == color
            )

            if role_w.get("approach"):
                king = board.king_of(color)

                if king is not None:
                    weight = HEAVY_APPROACH.get(info.move.piece.type, 0.0)
                    s += role_w["approach"] * weight * (
                        distance(board, info.move.from_square, king.square)
                        - distance(board, info.move.to_square, king.square)
                    )

        return s


# -------------------------------------------------------------------
# Personalities with a fixed profile
# -------------------------------------------------------------------

class Fixed(ProfileBot):
    """A personality that always uses the same profile."""

    def __init__(self, name, profile, seed=0):
        super().__init__(seed)
        self.name = name
        self._profile = profile

    def profile(self, ctx):
        return self._profile


FIXED = {
    # --- aggressive ---
    "berserk": BERSERK,
    "exec": prof({"mate_any": 120, "check_any": 2.5, "capture": 0.3,
                  "risk": -0.3},
                 {"weakest": {"approach": 0.5, "check": 2}}),
    "hound": prof({"risk": -0.4}, {"losing": {**HUNT, "capture": 3, "check": 4}}),
    "demo": prof({"pressure": 1.2, "reach": 0.15, "provoke": 0.3,
                  "capture": 0.5, "risk": -0.3, "fork": 1}),
    "raider": prof({"incursion": 2, "pressure": 0.8, "capture": 1.0,
                    "risk": -0.3, "push": 0.2},
                   {"any": {"threat": 0.8}}),
    "oppo": prof({"capture": 1, "loose": 1.5, "check_any": 1, "risk": -1,
                  "pressure": 0.3}),
    "cycle": prof({"capture": 0.2, "risk": -0.5}, {"hitter": HUNT}),
    # --- tactical / territorial / royal / pawn styles ---
    "forklift": prof({"fork": 2.0, "pressure": 1.0, "safe_threat": 1.5,
                      "safe_cap": 1.5, "risk": -0.8, "exposure": -0.5}),
    "invader": prof({"incursion": 1.5, "reach": 0.3, "pressure": 0.8,
                     "opens": 0.6, "exposure": -0.5, "loose_own": -0.5,
                     "capture": 0.3}),
    "bodyguard": prof({"escape": 1.5, "defended": 0.6, "king_room": 0.8,
                       "exposure": -1.0, "worst": -1.0, "loose_own": -1.0,
                       "safe_cap": 1.0, "risk": -1.0}),
    "kingbreaker": prof({"check_any": 3.0, "safe_check": 1.5,
                         "discovered": 3.0, "multi": 4.0, "pressure": 0.4,
                         "risk": -0.3, "exposure": -0.2, "capture": 0.3},
                        {"any": {"check": 1.0, "approach": 0.3}}),
    "promoter": prof({"push": 1.5, "promote": 6.0, "escape": 0.8,
                      "defended": 0.5, "exposure": -0.8, "risk": -0.8,
                      "capture": 0.3}),
    # --- defensive ---
    "turtle": TURTLE,
    "surv": prof({"king_exposure": -2.5, "king_room": 1.0, "exposure": -0.5,
                  "risk": -1, "safe_cap": 0.5, "develop": 0.2}),
    "fort": prof({"loose_own": -1.5, "defended": 1.0, "risk": -1.0,
                  "exposure": -0.5, "develop": 0.3, "safe_cap": 0.5}),
    "pacif": prof({"capture": -1.5, "big_cap": 6, "mate_any": 30, "risk": -1,
                   "exposure": -0.5, "develop": 0.4, "center": 0.2}),
    "saver": prof({"bad_trade": -3, "trade": -1, "safe_cap": 1.5, "risk": -1.2,
                   "exposure": -0.6}),
    "coward": prof({"exposure": -2.0, "worst": -1.5, "king_exposure": -1.5,
                    "escape": 2, "risk": -1.5, "safe_cap": 0.3}),
    "hoard": prof({"risk": -2.5, "exposure": -1.5, "bad_trade": -2,
                   "safe_cap": 0.5}),
    "counter": prof({"risk": -0.8, "exposure": -0.5, "develop": 0.3},
                    {"any": {"capture": -0.8}, "provoker": {**HUNT, "capture": 3.0}}),
    # --- political ---
    "diplo": prof({"risk": -0.8, "capture": 0.3},
                  {"weakest": {"capture": -0.8, "check": -2, "threat": -0.3,
                               "approach": -0.2},
                   "leader": {"capture": 2, "check": 3, "threat": 1,
                              "approach": 0.5, "loose": 1}}),
    "stirrer": prof({"provoke": 1.5, "risk": -1, "capture": 0.3,
                     "exposure": -0.3, "develop": 0.3}),
    "manip": prof({"provoke": 1.2, "risk": -1, "exposure": -0.4, "reach": 0.1,
                   "capture": 0.2}),
    "maker": prof({"risk": -0.8, "capture": 0.3},
                  {"leader": SPARE,
                   "chaser": {"capture": 2, "check": 3, "threat": 1,
                              "approach": 0.5}}),
    "balance": prof({"risk": -0.8, "capture": 0.2},
                    {"z": {"capture": 1.2, "check": 1.5, "threat": 0.5,
                           "approach": 0.2}}),
    # --- strategic ---
    "mat": prof({"mat": 1.5, "capture": 0.5, "risk": -1.5, "exposure": -0.8,
                 "loose": 1}, {"z": {"capture": 0.5}}),
    "pos": prof({"reach": 0.35, "center": 0.8, "develop": 0.8,
                 "king_exposure": -0.8, "defended": 0.2, "capture": 0.4,
                 "risk": -1, "exposure": -0.4}),
    "expand": prof({"reach": 0.5, "push": 0.8, "center": 0.3, "develop": 0.4,
                    "capture": 0.4, "risk": -0.8}),
    "center": prof({"center": 1.5, "reach": 0.3, "develop": 0.5,
                    "capture": 0.4, "risk": -1}),
    "minimax": prof({"worst": -2.5, "exposure": -0.5, "capture": 0.7,
                     "risk": -0.5, "loose": 0.5}),
    "para": prof({"exposure": -1.5, "worst": -1.5, "king_exposure": -2,
                  "risk": -1.5, "king_room": 0.8, "capture": 0.3}),
    "thrifty": prof({"combo": 2, "capture": 0.6, "check_any": 1, "develop": 0.5,
                     "center": 0.4, "risk": -1, "exposure": -0.4}),
    "strat": prof({"capture": 0.8, "loose": 1.5, "center": 0.6, "develop": 0.6,
                   "king_exposure": -0.6, "risk": -1, "exposure": -0.4,
                   "check_any": 1}),
    "chaos": prof({"provoke": 0.8, "reach": 0.25, "capture": 0.5,
                   "pressure": 0.3}, noise=3.0),
    # --- weird ---
    "gambler": GAMBLER,
    "pace": prof({"reach": 0.5, "provoke": 0.8, "capture": 0.5, "pressure": 0.4,
                  "risk": -0.5, "push": 0.2}),
    "hermit": prof({"develop": 0.8, "push": 0.4, "defended": 0.3,
                    "incursion": -2, "capture": 0.2, "safe_cap": 0.8,
                    "risk": -1, "loose_own": -0.5}),
    "nomad": prof({"stale": 1.0, "capture": 0.5, "risk": -0.8, "develop": 0.3}),
    "collect": prof({"cap_small": 2.5, "capture": 0.3, "risk": -0.8,
                     "loose": 0.8}),
    "showoff": prof({"check_any": 2.5, "fork": 3, "discovered": 3,
                     "promote": 5, "multi": 4, "capture": 0.6, "risk": -0.5}),
    "mirror": prof({"mirror": 3, "capture": 0.5, "risk": -0.8, "develop": 0.3}),
    "reck": prof({"center": 0.8, "develop": 0.6, "reach": 0.35, "risk": 0.5,
                  "capture": 0.4, "pressure": 0.5},
                 {"any": {"approach": 0.3}}),
    "sneak": prof({"safe_cap": 2.5, "risk": -2.5, "exposure": -0.8,
                   "loose": 1, "safe_check": 0.5}),
    "scav": prof({"loose": 3, "capture": 0.3, "risk": -1.2, "exposure": -0.3},
                 {"any": {"threat": 1.0}}),
    "janitor": prof({"risk": -0.8, "capture": 0.3}, {"fewest": HUNT}),
    "speed": prof({"push": 1.5, "promote": 8, "reach": 0.05, "risk": -0.8,
                   "exposure": -0.4, "capture": 0.3}),
    # --- adaptive, but with one profile ---
    "climber": prof({"risk": -0.8, "capture": 0.3},
                    {"above": HUNT}),
}


# -------------------------------------------------------------------
# Personalities that change during the game
# -------------------------------------------------------------------

class Sticky(ProfileBot):
    """Base for personalities that keep a target (or ally) between moves."""

    def __init__(self, name, seed=0):
        super().__init__(seed)
        self.name = name
        self.target = None
        self.since = 0

    def live(self, ctx, color):
        return color in ctx.others

    def forget(self):
        """Give up the current target (the 'opportunistic' trait)."""
        self.target = None
        self.since = -10 ** 6


class Killer(Sticky):
    """assassin: picks one opponent (the one with the weakest king) and
    keeps going for its king until that player is out."""

    def __init__(self, seed=0):
        super().__init__("killer", seed)

    def assign(self, ctx):
        if not self.live(ctx, self.target):
            game = ctx.match.game
            self.target = min(
                ctx.others,
                key=lambda c: (len(generate_all_legal_moves(game, c)),
                               TURN_ORDER.index(c)),
                default=None,
            )

        ctx.add_role(self.target, "target")

    def profile(self, ctx):
        return prof({"capture": 0.5, "risk": -0.3},
                    {"target": {"check": 6, "mate": 60, "approach": 0.8,
                                "capture": 2, "threat": 0.5}})


class Dodger(Sticky):
    """opportunistic survivor: attacks one target, but changes target when
    it becomes too dangerous to attack."""

    def __init__(self, seed=0):
        super().__init__("dodger", seed)

    def assign(self, ctx):
        def dangerous(c):
            return (
                ctx.threat_on_me.get(c, 0) > 4
                or ctx.strength[c] - ctx.strength[ctx.me] > 8
            )

        if not self.live(ctx, self.target) or dangerous(self.target):
            options = [c for c in ctx.others if not dangerous(c)]
            pool = options or ctx.others
            self.target = min(
                pool, key=lambda c: (ctx.strength[c], TURN_ORDER.index(c)),
                default=None,
            )

        ctx.add_role(self.target, "target")

    def profile(self, ctx):
        return prof({"capture": 0.4, "risk": -1.0, "exposure": -0.4},
                    {"target": {"capture": 2.5, "check": 3, "approach": 0.7,
                                "mate": 40, "threat": 1}})


class Ally(Sticky):
    """Cooperates with the opponent that is fighting the leader (the common
    enemy): never attacks it, and attacks the leader. Drops the alliance
    after 24 plies, or when the ally becomes the leader, and will take a
    loose piece of its ally whenever one is offered."""

    def __init__(self, seed=0, betray=False, name="ally"):
        super().__init__(name, seed)
        self.betray = betray

    def assign(self, ctx):
        stale = ctx.match.ply - self.since > 24

        if (
            not self.live(ctx, self.target)
            or self.target == ctx.leader
            or stale
        ):
            enemy = ctx.leader
            candidates = [c for c in ctx.others if c != enemy]
            hits = {
                c: sum(e.points for e in ctx.match.events
                       if e.kind == "capture" and e.player == c
                       and e.victim == enemy)
                for c in candidates
            }
            self.target = max(
                candidates,
                key=lambda c: (hits[c], -TURN_ORDER.index(c)),
                default=None,
            )
            self.since = ctx.match.ply

        ctx.add_role(self.target, "ally")

    def profile(self, ctx):
        ally = {"capture": -0.5, "check": -1, "loose": 4} if self.betray else {
            "capture": -2, "check": -4, "threat": -1, "loose": 3,
        }

        return prof({"risk": -0.8, "capture": 0.3},
                    {"ally": ally, "leader": HUNT})


class Traitor(Sticky):
    """Favors one opponent (never attacks it) until that opponent becomes
    too powerful, then turns on it for good and favors someone else."""

    def __init__(self, seed=0):
        super().__init__("traitor", seed)
        self.betrayed = set()

    def assign(self, ctx):
        if not self.live(ctx, self.target):
            free = [c for c in ctx.others if c not in self.betrayed]
            self.target = (
                min(free, key=lambda c: (ctx.strength[c], TURN_ORDER.index(c)))
                if free else None
            )

        t = self.target

        if t is not None and (
            ctx.strength[t] - ctx.strength[ctx.me] > 6 or t == ctx.leader
        ):
            self.betrayed.add(t)
            ctx.add_role(t, "betrayed")
            free = [c for c in ctx.others if c not in self.betrayed]
            self.target = (
                min(free, key=lambda c: (ctx.strength[c], TURN_ORDER.index(c)))
                if free else None
            )

        ctx.add_role(self.target, "favored")

        for c in self.betrayed:
            ctx.add_role(c, "betrayed")

    def profile(self, ctx):
        return prof({"risk": -0.8, "capture": 0.3},
                    {"favored": SPARE, "betrayed": HUNT})


class Phase(ProfileBot):
    """phase shifter: opening, middlegame or endgame profile, recomputed
    every move from the share of pieces captured (so it can go back)."""

    name = "phase"

    OPENING = prof({"develop": 1.5, "center": 0.8, "push": 0.3,
                    "king_exposure": -1, "risk": -1.2, "defended": 0.3,
                    "exposure": -0.5, "safe_cap": 0.6, "loose": 0.5})
    MIDDLE = prof({"loose": 2, "capture": 0.8, "risk": -1, "exposure": -0.4,
                   "check_any": 0.8},
                  {"skirm": {"capture": 2, "threat": 0.8, "check": 1.5},
                   "weakest": {"capture": 0.5}})
    END = prof({"king_exposure": -1.5, "king_room": 0.6, "push": 0.8,
                "promote": 5, "bad_trade": -2, "capture": 0.5, "risk": -1},
               {"any": {"capture": 1.0, "check": 2, "approach": 0.5,
                        "mate": 40}})

    def phase_of(self, ctx):
        if ctx.endgame:
            return "end"

        return "opening" if ctx.captured_fraction < 0.25 else "middle"

    def profile(self, ctx):
        return {"opening": self.OPENING, "middle": self.MIDDLE,
                "end": self.END}[self.phase_of(ctx)]


class Chameleon(ProfileBot):
    """
    Scores six modes from the current situation (0-100) and plays the
    profile of the best one; it only switches when another mode is at
    least 15 points higher than the current one (hysteresis).
    """

    name = "cham"

    MODES = {
        "anti": prof({"risk": -0.8, "exposure": -0.5, "capture": 0.4},
                     {"aggressor": {"capture": 2.5, "threat": 1.0,
                                    "check": 1.5, "loose": 1.5}}),
        "opportunist": prof({"loose": 2, "risk": -1.2, "capture": 0.5},
                            {"skirm": {"capture": 2, "threat": 0.8,
                                       "check": 1.5, "loose": 1},
                             "distressed": {"capture": 1, "loose": 1}}),
        "defensive": prof({"exposure": -1.5, "worst": -1, "king_exposure": -1.5,
                           "escape": 1.5, "risk": -1.5, "safe_cap": 0.8}),
        "predator": prof({"risk": -0.8, "capture": 0.4},
                         {"weakest": {**HUNT, "capture": 3}}),
        "dominance": prof({"exposure": -1.0, "risk": -1.2, "safe_cap": 1.0,
                           "defended": 0.3},
                          {"chaser": {"capture": 2, "check": 2, "threat": 1}}),
        "desperation": prof({"risk": 0.6, "capture": 1.5, "check_any": 1.5,
                             "pressure": 0.4}, noise=1.5),
    }

    def __init__(self, seed=0):
        super().__init__(seed)
        self.mode = "opportunist"
        self.scores = {}

    def activation(self, ctx):
        top_aggr = max(ctx.aggression.get(c, 0) for c in ctx.others) \
            if ctx.others else 0
        engaged_loss = max(ctx.skirm.values(), default=0)
        threat = sum(ctx.threat_on_me.values())
        spread = ctx.mean_others - min(
            (ctx.strength[c] for c in ctx.others), default=ctx.mean_others
        )

        return {
            "anti": min(100, 12 * top_aggr),
            "opportunist": min(100, 15 * engaged_loss) if ctx.engaged else 0,
            "defensive": min(100, 15 * threat + (40 if ctx.me_in_check else 0)),
            "predator": min(100, 7 * spread),
            "dominance": (
                min(100, 10 + 5 * ctx.lead) if ctx.is_leader else 0
            ),
            "desperation": (
                min(100, 40 + 4 * (ctx.strength[ctx.weakest] - ctx.strength[ctx.me]))
                if ctx.is_last and ctx.weakest is not None else 0
            ),
        }

    def profile(self, ctx):
        self.scores = self.activation(ctx)
        best = max(self.scores, key=lambda k: self.scores[k])

        if self.scores[best] >= self.scores.get(self.mode, 0) + 15:
            self.mode = best

        return self.MODES[self.mode]


class Blender(ProfileBot):
    """A personality whose profile slides between two others with a
    number t in [0, 1] computed from the situation."""

    def __init__(self, name, start, end, t_of, seed=0, base_roles=None):
        super().__init__(seed)
        self.name = name
        self.start, self.end, self.t_of = start, end, t_of

    def profile(self, ctx):
        return blend(self.start, self.end, clamp(self.t_of(ctx)))


def _lead_vs_mean(ctx):
    return ctx.strength[ctx.me] - ctx.mean_others


def make_blenders(seed):
    snow_out = prof({"exposure": -1.2, "risk": -1.5, "safe_cap": 1.0,
                     "king_exposure": -1, "defended": 0.4},
                    {"chaser": {"capture": 1, "threat": 0.5}})
    return {
        "predator": Blender(
            "predator", TURTLE,
            prof({"capture": 2, "risk": -0.5, "check_any": 1.5},
                 {"weakest": HUNT}),
            lambda c: (1 - c.others_material / (3 * START_MATERIAL)) / 0.6,
            seed),
        "desp": Blender(
            "desp", NORMAL, RECKLESS,
            lambda c: 0.5 - _lead_vs_mean(c) / 20, seed),
        "snowball": Blender(
            "snowball", BERSERK, snow_out,
            lambda c: c.lead / 10 if c.is_leader else 0.0, seed),
        "underdog": Blender(
            "underdog", NORMAL,
            blend(GAMBLER, prof({"provoke": 1.0}), 0.5),
            lambda c: (c.mean_others - c.strength[c.me]) / 10, seed),
        "bloomer": Blender(
            "bloomer", TURTLE, BERSERK,
            lambda c: 1.0 if len(c.active) <= 2
            else (c.captured_fraction - 0.25) / 0.45, seed),
        "planner": Blender(
            "planner",
            prof({"push": 0.5, "promote": 3, "bad_trade": -2, "exposure": -0.6,
                  "risk": -1, "develop": 0.4, "safe_cap": 1,
                  "king_exposure": -0.6}),
            prof({"push": 1.0, "promote": 5, "bad_trade": -2, "exposure": -0.6,
                  "risk": -1, "king_center": 1.2, "safe_cap": 1,
                  "king_exposure": -0.3}),
            lambda c: (c.captured_fraction - 0.2) / 0.4, seed),
        "zoo": Blender(
            "zoo",
            prof({"mate_any": -40, "check_any": -1.5, "capture": 0.8,
                  "risk": -1, "loose": 1}),
            prof({"mate_any": 20, "check_any": 1.5, "capture": 1.5,
                  "risk": -0.8, "loose": 1}),
            lambda c: c.lead / 12 if c.is_leader else 0.0, seed),
        "gambit": Blender(
            "gambit",
            prof({"risk": 0.6, "center": 0.8, "develop": 0.8, "capture": 0.4},
                 {"any": {"approach": 0.3}}),
            NORMAL,
            lambda c: (c.captured_fraction - 0.15) / 0.2, seed),
    }


class Peace(ProfileBot):
    """peacemaker: passive until one opponent gets far ahead, then goes
    after that leader."""

    name = "peace"

    def profile(self, ctx):
        margin = (
            ctx.strength[ctx.leader] - ctx.strength[ctx.chaser]
            if ctx.chaser is not None else 0.0
        )
        passive = prof({"risk": -1, "develop": 0.4, "exposure": -0.4,
                        "safe_cap": 0.8})
        anti = prof({"risk": -0.8}, {"leader": {"capture": 2.5, "check": 3,
                                                  "threat": 1, "approach": 0.5}})

        return blend(passive, anti, clamp(margin / 10))


class Dom(ProfileBot):
    """dominance seeker: tries to become the strongest, then suppresses
    everybody."""

    name = "dom"

    def profile(self, ctx):
        if ctx.is_leader:
            return prof({"risk": -0.6, "capture": 0.8},
                        {"any": {"capture": 1.5, "check": 2, "threat": 0.8,
                                 "approach": 0.3}})

        return prof({"capture": 1.2, "risk": -0.8},
                    {"leader": {"capture": 2.5, "check": 2, "threat": 1,
                                "approach": 0.5}})


class Koth(ProfileBot):
    """king of the hill: when on top, protects the lead and hits whoever
    threatens it; when not, goes after the leader."""

    name = "koth"

    def profile(self, ctx):
        if ctx.is_leader:
            return prof({"exposure": -1.2, "risk": -1.5, "king_exposure": -1,
                         "safe_cap": 1},
                        {"chaser": {"capture": 2, "check": 2, "threat": 1},
                         "provoker": {"capture": 2, "check": 2, "threat": 1}})

        return prof({"capture": 1, "risk": -0.8}, {"leader": HUNT})


class Contra(ProfileBot):
    """contrarian: never plays the move that looks best; picks among the
    next few, still avoiding the worst blunders."""

    name = "contra"

    PROFILE = prof({"capture": 1, "check_any": 1, "risk": -0.8, "exposure": -0.3})

    def profile(self, ctx):
        return self.PROFILE

    def select(self, scored):
        ranked = sorted(scored, key=lambda x: -x[0])
        top = ranked[0][0]
        rest = [(s, m) for s, m in ranked if s < top - 1e-9]
        pool = rest[:8] or ranked

        return self.rng.choice(pool)[1]


# -------------------------------------------------------------------
# Registry
# -------------------------------------------------------------------

def _fixed(name):
    return lambda seed=0: Fixed(name, FIXED[name], seed)


REGISTRY = {name: _fixed(name) for name in FIXED}
REGISTRY.update({
    "killer": lambda seed=0: Killer(seed),
    "dodger": lambda seed=0: Dodger(seed),
    "ally": lambda seed=0: Ally(seed),
    "judas": lambda seed=0: Ally(seed, betray=True, name="judas"),
    "traitor": lambda seed=0: Traitor(seed),
    "phase": lambda seed=0: Phase(seed),
    "cham": lambda seed=0: Chameleon(seed),
    "peace": lambda seed=0: Peace(seed),
    "dom": lambda seed=0: Dom(seed),
    "koth": lambda seed=0: Koth(seed),
    "contra": lambda seed=0: Contra(seed),
})

for _name in ("predator", "desp", "snowball", "underdog", "bloomer",
              "planner", "zoo", "gambit"):
    REGISTRY[_name] = (
        lambda seed=0, n=_name: make_blenders(seed)[n]
    )

# The four hand-written styles (foursight/styles.py) join the registry.
from foursight.styles import STYLES as _STYLES  # noqa: E402

for _name, _cls in _STYLES.items():
    REGISTRY[_name] = lambda seed=0, cls=_cls: cls(seed)

# Names in the notes this came from -> short names used here.
LONG_NAMES = {
    "berserker": "berserk", "assassin": "killer", "executioner": "exec",
    "bloodhound": "hound", "demolitionist": "demo", "raider": "raider",
    "opportunist": "oppo", "revenant": "revenant", "turtle": "turtle",
    "survivor": "surv", "fortress": "fort", "pacifist": "pacif",
    "conservator": "saver", "coward": "coward", "hoarder": "hoard",
    "counterpuncher": "counter", "diplomat": "diplo",
    "opportunistic ally": "ally", "warmonger": "stirrer",
    "peacemaker": "peace", "manipulator": "manip", "kingmaker": "maker",
    "traitor": "traitor", "balancekeeper": "balance",
    "opportunistic traitor": "judas", "materialist": "mat",
    "positionist": "pos", "expansionist": "expand", "centralist": "center",
    "endgame planner": "planner", "minimaxer": "minimax", "paranoid": "para",
    "opportunistic strategist": "strat", "thrifty": "thrifty",
    "chaos theory": "chaos", "gambler": "gambler", "pacemaker": "pace",
    "hermit": "hermit", "nomad": "nomad", "collector": "collect",
    "showoff": "showoff", "mirror": "mirror", "contrarian": "contra",
    "reckless": "reck", "opportunistic coward": "sneak",
    "zookeeper": "zoo", "gambit master": "gambit", "scavenger": "scav",
    "janitor": "janitor", "speedrunner": "speed", "chameleon": "cham",
    "opportunistic predator": "predator", "desperate": "desp",
    "snowballer": "snowball", "underdog": "underdog",
    "opportunistic survivor": "dodger", "dominance seeker": "dom",
    "revenge cycle": "cycle", "late bloomer": "bloomer",
    "phase shifter": "phase", "social climber": "climber",
    "king of the hill": "koth",
}


def personality(name, seed=0):
    return REGISTRY[name](seed)


# The newer personalities and their registry entries.
from foursight import personalities_more  # noqa: E402,F401
