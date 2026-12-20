"""
More personalities (registered in personalities.REGISTRY; imported from the
bottom of foursight/personalities.py).

    usurper       goes for whoever is in first place, to take the position;
                  when it is first itself it protects the lead
    opener        opens files, diagonals and lanes for its sliding pieces
    ambusher      quiet, safe moves that create threats on loose pieces
    optop         opportunistic opportunist: every move it picks the
                  opponent it can profit from most right now
    rpred         reverse predator: patient, then hunts the STRONGEST
                  opponent as the board empties
    comeback      comeback kid: aggressive when behind, careful when ahead
    parasite      shadows the strongest player and feeds on its fights
    escalator     grows more aggressive as the game goes on
    deesc         de-escalator: grows more careful as the game goes on
    crown         crown sniper: safe, profitable captures from whoever is
                  loosest (optop's target), and the leader when it can be
                  hit without risk
    converter     thrifty when ahead or level, comeback's aggression when
                  behind
"""

from foursight.personalities import (
    BERSERK, HUNT, NORMAL, START_MATERIAL, TURTLE, Blender, ProfileBot,
    blend, clamp, prof,
)
from foursight.rules import is_square_attacked
from foursight.styles import MATERIAL


class Usurper(ProfileBot):
    name = "usurper"

    def profile(self, ctx):
        if ctx.is_leader:
            return prof({"risk": -1.0, "exposure": -0.6, "safe_cap": 1.0,
                         "king_exposure": -0.8, "defended": 0.3},
                        {"chaser": {"capture": 1.5, "check": 1.5,
                                    "threat": 0.6}})

        return prof({"risk": -0.6, "capture": 0.8, "check_any": 1.0},
                    {"leader": {**HUNT, "capture": 3.5, "check": 4.0,
                                "approach": 0.8}})


class OptOp(ProfileBot):
    """Picks a new target each move: the opponent from whom it can win the
    most right now (captures that are not simply recaptured)."""

    name = "optop"

    def assign(self, ctx):
        match = ctx.match
        board = match.game.board
        me = ctx.me
        best = {}

        for move in match.legal_moves():
            victim = move.captured_piece

            if victim is None or victim.zombie:
                continue

            points = match.rules.capture_points[victim.type]
            mover = MATERIAL[move.piece.type]
            recapture = any(
                is_square_attacked(board, move.to_square, c)
                for c in ctx.others if c != victim.color
            ) or is_square_attacked(board, move.to_square, victim.color)
            profit = points - (0.5 * mover if recapture else 0)

            best[victim.color] = max(best.get(victim.color, -99), profit)

        self.opportunity = best
        ranked = sorted(best, key=lambda c: -best[c])

        if ranked and best[ranked[0]] > 0:
            ctx.add_role(ranked[0], "target")

    def profile(self, ctx):
        return prof({"capture": 0.8, "risk": -0.8, "exposure": -0.3,
                     "develop": 0.4, "center": 0.2},
                    {"target": {"capture": 2.5, "loose": 2.0, "check": 2.5,
                                "threat": 0.8, "approach": 0.3,
                                "mate": 40}})


class Comeback(ProfileBot):
    name = "comeback"

    def profile(self, ctx):
        behind = clamp((ctx.mean_others - ctx.strength[ctx.me]) / 10, -1, 1)

        if behind >= 0:
            return blend(NORMAL, BERSERK, behind)

        return blend(NORMAL, TURTLE, -behind)


class Parasite(ProfileBot):
    """Never attacks the strongest player; moves up to it and takes what
    its fights leave loose."""

    name = "parasite"

    def profile(self, ctx):
        return prof(
            {"risk": -0.9, "exposure": -0.4, "develop": 0.3},
            {"leader": {"capture": -1.0, "check": -2.0, "approach": 0.4},
             "skirm": {"capture": 2.0, "loose": 1.5, "threat": 0.8},
             "distressed": {"capture": 1.5, "loose": 1.0},
             "losing": {"capture": 0.8}},
        )


class Crown(OptOp):
    """Optop's target choice, plus the leader as a second target. The
    risk and exposure weights are stricter than optop's, so a capture
    that costs more than it wins is not played (never a sacrifice just to
    hurt the leader)."""

    name = "crown"

    def profile(self, ctx):
        return prof(
            {"capture": 0.92, "loose": 0.8, "safe_cap": 1.0, "risk": -0.64,
             "exposure": -0.24, "develop": 0.4, "center": 0.2, "reach": 0.11,
             "check_any": 0.5},
            {"target": {"capture": 2.9, "loose": 2.4, "check": 2.5,
                        "threat": 0.8, "approach": 0.3, "mate": 40,
                        "safe_cap": 1.25},
             "leader": {**HUNT, "capture": 2.0, "check": 2.0, "loose": 1.2,
                        "safe_cap": 1.5}},
        )


class Converter(ProfileBot):
    """Thrifty's careful play, tightened up when it leads; comeback's
    aggression when it is behind."""

    name = "converter"

    def profile(self, ctx):
        base = prof({"combo": 2, "capture": 0.66, "check_any": 1,
                     "develop": 0.5, "center": 0.4, "risk": -0.85,
                     "exposure": -0.3, "loose": 1.15, "safe_cap": 1.2,
                     "defended": 0.35})
        behind = clamp((ctx.mean_others - ctx.strength[ctx.me]) / 10, -1, 1)

        if behind >= 0:
            return blend(base, BERSERK, behind)

        return blend(base, TURTLE, -behind * 0.5)


def _opener():
    return prof({"opens": 0.5, "develop": 0.8, "push": 0.3, "capture": 0.6,
                 "risk": -1.0, "exposure": -0.4, "reach": 0.15})


def _ambusher():
    return prof({"safe_threat": 1.0, "fork": 1.5, "discovered": 2.0,
                 "risk": -1.2, "exposure": -0.4, "capture": 0.5,
                 "develop": 0.3})


class Fixed2(ProfileBot):
    def __init__(self, name, profile, seed=0):
        super().__init__(seed)
        self.name = name
        self._profile = profile

    def profile(self, ctx):
        return self._profile


def _predator_t(ctx):
    return (1 - ctx.others_material / (3 * START_MATERIAL)) / 0.6


def _ply_t(ctx):
    return ctx.match.ply / 160


def register(registry, long_names):
    registry["usurper"] = lambda seed=0: Usurper(seed)
    registry["optop"] = lambda seed=0: OptOp(seed)
    registry["comeback"] = lambda seed=0: Comeback(seed)
    registry["parasite"] = lambda seed=0: Parasite(seed)
    registry["crown"] = lambda seed=0: Crown(seed)
    registry["converter"] = lambda seed=0: Converter(seed)
    registry["opener"] = lambda seed=0: Fixed2("opener", _opener(), seed)
    registry["ambush"] = lambda seed=0: Fixed2("ambush", _ambusher(), seed)
    registry["rpred"] = lambda seed=0: Blender(
        "rpred", TURTLE,
        prof({"capture": 2, "risk": -0.5, "check_any": 1.5},
             {"leader": HUNT}),
        _predator_t, seed)
    registry["escalator"] = lambda seed=0: Blender(
        "escalator", prof({"risk": -1.2, "capture": 0.5, "exposure": -0.5,
                           "develop": 0.4}),
        BERSERK, _ply_t, seed)
    registry["deesc"] = lambda seed=0: Blender(
        "deesc", BERSERK,
        prof({"risk": -1.2, "capture": 0.5, "exposure": -0.5,
              "develop": 0.4}),
        _ply_t, seed)
    long_names.update({
        "usurper": "usurper", "opener": "opener", "ambusher": "ambush",
        "opportunistic opportunist": "optop", "reverse predator": "rpred",
        "comeback kid": "comeback", "parasitic": "parasite",
        "escalator": "escalator", "de-escalator": "deesc",
        "crown sniper": "crown",
    })


from foursight import personalities as _p  # noqa: E402

register(_p.REGISTRY, _p.LONG_NAMES)
