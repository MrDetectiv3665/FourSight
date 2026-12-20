"""
Hidden secondary traits for the personality bots.

A bot can carry a few traits that bend its main playstyle without
changing what it is. They are given in the player spec after a slash:

    gambler/vengeful+greedy       exactly these traits
    gambler/?                     two traits drawn at random (by the seed)
    gambler/?3                    three drawn at random

Nothing in a bot's name or output shows them (hidden). Each trait works in
up to three places in ProfileBot.choose:

    before_assign   memory-ish things (forget a target)
    add_roles       marks opponents (an ally to spare, the richest player)
    shape           adds to or scales the weights of the profile

Traits layer on top of the profile (after any tuning), so a trait only
nudges: the main personality still decides most of the move.
"""

import random

NUDGE = {"capture": 1.5, "check": 1.5, "threat": 0.5, "approach": 0.2}
SPARE_ALLY = {"capture": -2.0, "check": -3.0, "threat": -0.5,
              "approach": -0.2}
RICH = {"capture": 1.5, "check": 1.0, "threat": 0.5, "approach": 0.25}


def _edit(profile, add=None, roles=None, scale=None):
    """A copy of `profile` with weights added to, role weights added, and
    named weights (also in the roles) multiplied."""
    from foursight.personalities import Profile

    new = Profile(
        dict(profile.w),
        {r: dict(v) for r, v in profile.roles.items()},
        profile.noise,
    )

    for key, value in (add or {}).items():
        new.w[key] = new.w.get(key, 0.0) + value

    for role, weights in (roles or {}).items():
        target = new.roles.setdefault(role, {})

        for key, value in weights.items():
            target[key] = target.get(key, 0.0) + value

    for key, factor in (scale or {}).items():
        if key in new.w:
            new.w[key] *= factor

        for weights in new.roles.values():
            if key in weights:
                weights[key] *= factor

    return new


def helpers_of(ctx, window=60):
    """Opponents who recently took a piece from a player that has hurt me:
    the temporary allies."""
    harmers = {c for c, v in ctx.harm.items() if v > 0}
    helpers = set()

    for e in ctx.match.events:
        if (
            e.kind == "capture" and e.player is not None
            and e.ply >= ctx.match.ply - window
            and e.victim in harmers and e.player != ctx.me
            and e.player in ctx.others and e.player not in harmers
        ):
            helpers.add(e.player)

    return helpers


# --- the traits ---------------------------------------------------------

def vengeful(bot, ctx, profile):
    return _edit(profile, roles={"grudge": NUDGE, "hitter": NUDGE})


def greedy(bot, ctx, profile):
    return _edit(profile, add={"capture": 0.4})


def fearful(bot, ctx, profile):
    return _edit(profile, add={"king_exposure": -1.0, "king_room": 0.3,
                               "exposure": -0.2})


def opportunistic(bot, ctx, profile):
    return _edit(profile, add={"loose": 0.5},
                 roles={"skirm": {"capture": 0.8}, "distressed": {"capture": 0.8}})


def impatient(bot, ctx, profile):
    return _edit(profile, scale={"capture": 1.3, "loose": 1.3, "mat": 1.3,
                                 "develop": 0.6, "center": 0.6, "push": 0.6,
                                 "reach": 0.6})


def calculating(bot, ctx, profile):
    return _edit(profile, add={"risk": -0.4, "exposure": -0.3, "worst": -0.4})


def loyal(bot, ctx, profile):
    return profile                       # works through add_roles


def jealous(bot, ctx, profile):
    return profile                       # works through add_roles


TRAITS = {
    "vengeful": vengeful, "greedy": greedy, "fearful": fearful,
    "opportunistic": opportunistic, "loyal": loyal, "impatient": impatient,
    "calculating": calculating, "jealous": jealous,
}


# --- hooks used by ProfileBot.choose ----------------------------------------

def before_assign(bot, ctx):
    if "opportunistic" in bot.traits and hasattr(bot, "forget"):
        if bot.rng.random() < 0.25:
            bot.forget()


def add_roles(bot, ctx):
    if "loyal" in bot.traits:
        for color in helpers_of(ctx):
            ctx.add_role(color, "ally")

    if "jealous" in bot.traits and ctx.others:
        richest = max(ctx.others, key=lambda c: ctx.material.get(c, 0))
        ctx.add_role(richest, "rich")


def shape(bot, ctx, profile):
    for name in bot.traits:
        profile = TRAITS[name](bot, ctx, profile)

    if "loyal" in bot.traits:
        profile = _edit(profile, roles={"ally": SPARE_ALLY})

    if "jealous" in bot.traits:
        profile = _edit(profile, roles={"rich": RICH})

    return profile


def parse(text, seed=0):
    """The trait names in `text` ('vengeful+greedy', '?', '?3')."""
    text = text.strip().lower()

    if text.startswith("?"):
        count = int(text[1:]) if text[1:] else 2
        rng = random.Random(seed * 7919 + 13)

        return tuple(rng.sample(sorted(TRAITS), min(count, len(TRAITS))))

    names = tuple(n.strip() for n in text.split("+") if n.strip())

    for name in names:
        if name not in TRAITS:
            raise ValueError(
                f"unknown trait {name!r}: {', '.join(sorted(TRAITS))}"
            )

    return names
