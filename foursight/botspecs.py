"""
Players by name: the spec strings used by tools/play.py and tools/arena.py.

    factory = make_factory("placement:auto:par")      # random, greedy,
    player = factory(seed)                            # search:N, a personality ...

Kept in the package (not in a script) so that worker processes can import it.
See tools/play.py for the list of specs and their options.
"""

from foursight import traits
from foursight.arena import GreedyPlayer, RandomPlayer, SearchPlayer
from foursight.human import HumanPlayer
from foursight.placement import PlacementParams
from foursight.personalities import LONG_NAMES, REGISTRY
from foursight.styles import Hunter

DEFAULT_QDEPTH = 3       # captures looked at past the search depth


def make_factory(spec):
    # "gambler/vengeful+greedy" or "gambler/?": hidden traits (traits.py)
    base, slash, trait_text = spec.partition("/")

    if slash:
        factory = make_factory(base)

        def with_traits(seed):
            player = factory(seed)
            player.traits = traits.parse(trait_text, seed)
            player.label = f"{player.name}[{'+'.join(player.traits)}]"

            return player

        traits.parse(trait_text)           # a bad name fails now
        return with_traits

    kind, _, arg = spec.partition(":")
    kind = kind.strip().lower()
    kind = {"revenge": "revenant"}.get(kind, kind)      # its old name

    if kind == "human":
        return lambda seed: HumanPlayer(seed)
    if kind == "tetrarch":            # an external engine, see foursight/external.py
        from foursight.external import TetrarchPlayer

        return lambda seed: TetrarchPlayer(seed, arg)
    if kind == "random":
        return lambda seed: RandomPlayer(seed)
    if kind == "greedy":
        return lambda seed: GreedyPlayer(seed)
    if kind in ("search", "placement"):
        # kind:depth[:qplies[:qbreadth]]   e.g. placement:1:3 or placement:2:2:2
        # kind:auto[:qplies[:qbreadth]]    iterative deepening on the clock
        parts = arg.split(":") if arg else []
        prune = kind == "placement" and "noprune" not in parts or "prune" in parts
        parallel = True if "par" in parts else None
        # time2: more thinking time when one of my pieces is attacked
        think_hard = "time2" in parts
        time3 = "time3" in parts          # time allocation: see SearchPlayer
        cheap = "cheap" in parts          # no make/undo ordering below the root
        timed_spec = bool(parts) and parts[0] == "auto"
        # timed bots: cheap capture order in quiescence (qfast) and the
        # instant depth-1 fallback are on unless switched off
        quick_q = "qfast" in parts or (timed_spec and "noqfast" not in parts)
        instant = timed_spec and "noinstant" not in parts
        # qsee: quiescence skips losing captures; on for timed specs (A/B,
        # 48 games at mt2: avg place 2.20 vs 2.80), noqsee switches it off
        qsee = "qsee" in parts or (timed_spec and "noqsee" not in parts)
        # Saving a piece that is already attacked. Timed placement specs
        # have it at every depth by default (A/B, 260 games: 2.42 vs 2.58
        # places); `nosave` switches it off, `save` limits it to depth 1,
        # `saveall` asks for the default explicitly.
        save_default = kind == "placement" and timed_spec
        savethreat = (
            "nosave" not in parts
            and (save_default or "save" in parts or "saveall" in parts)
        )
        save_depth = 1 if ("save" in parts and "saveall" not in parts) else 99
        # `saved3`: the save-threatened penalty only up to depth 3 (a deeper
        # search already sees the recapture; see findings, "savethreat")
        for x in parts:
            if x.startswith("saved") and x[5:].isdigit():
                save_depth = int(x[5:])
        # 2026-11-26: tm2 (clock bank), book (opening book) and the
        # mat1.0:temp14 evaluation weights are the defaults for timed
        # placement specs (the best-rated spec in the arenas, and the
        # optimum of the evaluation backtest). `notm2`, `nobook`,
        # `mat0.25` and `temp10` bring the old behaviour back.
        tm2 = "tm2" in parts or (save_default and "notm2" not in parts)
        partial = "recheck" in parts
        # mate1 (0.03 places; mate1x0.1): a checkmate that scores within
        # that of the best move, in a sure win, is played (arena 25 game 32)
        mate1 = 0.0

        for x in parts:
            if x == "mate1":
                mate1 = 0.03
            elif x.startswith("mate1x") and x[6:].replace(".", "", 1).isdigit():
                mate1 = float(x[6:])
        # the compiled search core (foursight.native): the default for timed
        # placement specs when the library is built (2026-11-29: -0.31 places
        # at equal time, 111 starts, z -5); `nonative` brings Python back
        oppm_two = "oppm2" in parts
        oppm_pair = "oppmpair" in parts
        oppm_two = oppm_two or oppm_pair
        oppm_seat = oppm_two or "oppmseat" in parts
        oppm = "oppm" in parts or oppm_two or oppm_seat          # native search only (foursight.oppmodel)
        root_prune = "rootprune" in parts   # native search only, two-player
        legal_exchange = "legalx" in parts
        no_claim = "noclaim" in parts   # opponents never claim the win in the tree
        tt_move = "ttmove" in parts     # native search only (Game.tt_move)
        use_native = (True if "native" in parts
                      else ("auto" if save_default and "nonative" not in parts
                            else False))
        escape = "noescape" not in parts
        save_weight = None
        # Defaults for timed placement specs, from the A/Bs and the survey:
        # qevade (a checked player may not pass in quiescence), savenew (the
        # exposure penalty also applies to moves that create the exposure,
        # except checkmates) and len60 (the clock is spread over 60 own
        # moves). Proxies improve (exposed pieces, tactic suite) and the
        # 157-game A/B showed no harm. `noqevade`, `nosavenew` and `len35`
        # bring the old behaviour back.
        qevade = "qevade" in parts or (save_default and "noqevade" not in parts)
        save_new = "savenew" in parts or (
            save_default and savethreat and "nosavenew" not in parts)
        game_length = 60 if save_default else 35
        # bud2: think twice as long per move on a clock (the 115-start
        # endgame A/B, three runs: about -0.16 places, z -3; the clock
        # runs down sooner but nobody flagged). `bud1` brings the old
        # budget back.
        budget_scale = 2.0 if save_default else 1.0
        cash = 0.0                  # cash0.2: take a sure free capture within 0.2 places of the best move
        min_depth = max([int(x[4:]) for x in parts if x.startswith("mind") and x[4:].isdigit()] or [0])
        save_cap = "savecap" in parts
        book2 = "book2" in parts
        matenet = "matenet" in parts
        threat = "threat" in parts
        fastwin = "fastwin" in parts
        crit = "crit" in parts
        vary = "vary" in parts
        fastopen = "fastopen" in parts
        margin = "margin" in parts
        keepmat = "keepmat" in parts
        reserve = "reserve" in parts
        bookvary = None
        if "bookvary" in parts:
            from foursight.book import Book
            bookvary = Book.default()
        ratio_cap = None            # rcap10: at most 10x growth predicted per depth
        # fork: sure forks, for and against, at the root (foursight.forks);
        # forkfar0.5: share counted when the victim is not next to move;
        # forkoff0.7 / forkdef0.3: share of a sure fork's points that count
        # when we make it / allow it
        fork = "fork" in parts
        fork_far = next((float(x[7:]) for x in parts if x.startswith("forkfar")
                         and x[7:].replace(".", "", 1).isdigit()), None)
        fork_off = next((float(x[7:]) for x in parts if x.startswith("forkoff")
                         and x[7:].replace(".", "", 1).isdigit()), None)
        fork_def = next((float(x[7:]) for x in parts if x.startswith("forkdef")
                         and x[7:].replace(".", "", 1).isdigit()), None)
        coopmate = "coopmate" in parts   # root: avoid mates two opponents can make
        chkext = 2 if "chkext" in parts else 0    # check extension (A/B first)
        book = None

        if "book" in parts or "book2" in parts or (save_default and "nobook" not in parts):
            from foursight.book import Book
            book = Book.default()
        beam = next((int(x[4:]) for x in parts if x.startswith("beam")
                     and x[4:].isdigit()), None)
        # sched8-6-4-3: beam per ply below the root (see Game.beam_schedule)
        schedule = next((tuple(int(n) for n in x[5:].split("-"))
                         for x in parts if x.startswith("sched")), None)

        if schedule is not None and beam is None:
            beam = schedule[0]

        if kind == "placement" and "notiered" not in parts:
            # the default: ordered moves, only the best 8 searched per node
            beam = 8 if beam is None else beam
            tiered = True
        else:
            tiered = "tiered" in parts or beam is not None

        # kc0.2 / kp0.1 / hang0.5: king-safety and hanging-piece weights of
        # the placement evaluation; ev2 sets all three to a first guess
        # (untuned), which kc/kp/hang then override
        params = None
        weights = {
            "hanging_weight": 0.5, "king_cover_weight": 0.3,
            "king_pressure_weight": 0.4,
        } if "ev2" in parts else {}

        # exactend: the end of the game is scored by the final ranking
        if "exactend" in parts:
            weights["exact_end"] = True

        # lateok: with exactend, the per-ply cost of a late end applies to the
        # winner only (a loser no longer hurries to lose)
        if "lateok" in parts:
            weights["late_winner_only"] = True

        # pawnadv / pawnadv0.5: bonus for pawns with a clear road to promoting
        for x in parts:
            if x == "pawnadv":
                weights["pawn_weight"] = 1.0
            elif x.startswith("pawnadv") and x[7:].replace(".", "", 1).isdigit():
                weights["pawn_weight"] = float(x[7:])

        for x in parts:
            for name, key in (("king_cover_weight", "kc"),
                              ("king_pressure_weight", "kp"),
                              ("hanging_weight", "hang")):
                text = x[len(key):]

                if x.startswith(key) and text.replace(".", "", 1).isdigit():
                    weights[name] = float(text)

            # mat0.6: points of strength per point of material (default 0.25)
            if x.startswith("mat") and x[3:].replace(".", "", 1).isdigit():
                weights["material_weight"] = float(x[3:])

            # temp17: points of difference that make a 73% favourite
            if x.startswith("temp") and x[4:].replace(".", "", 1).isdigit():
                weights["temperature"] = float(x[4:])

            # sw0.15: places taken off per point of material left exposed
            # (default 0.075)
            if x.startswith("sw") and x[2:].replace(".", "", 1).isdigit():
                save_weight = float(x[2:])

            # cash0.2 (cash alone = 0.2): see SearchPlayer._cash_adjust
            if x.startswith("cash") and x[4:].replace(".", "", 1).isdigit():
                cash = float(x[4:])

            # rcap10: predict at most 10 times the time for the next depth
            if x.startswith("rcap") and x[4:].replace(".", "", 1).isdigit():
                ratio_cap = float(x[4:])

            # bud1.5: think 1.5 times as long per move (default 2 for timed
            # placement specs, else 1)
            if x.startswith("bud") and x[3:].replace(".", "", 1).isdigit():
                budget_scale = float(x[3:])

            # len55: spread the clock over 55 moves each (default 35)
            if x.startswith("len") and x[3:].isdigit():
                game_length = int(x[3:])

            # dev1.14: points of strength per developed piece (default 0.3)
            if x.startswith("dev") and x[3:].replace(".", "", 1).isdigit():
                weights["development_weight"] = float(x[3:])

            # cp0.64: strength lost while in check (default 1.0)
            if x.startswith("cp") and x[2:].replace(".", "", 1).isdigit():
                weights["check_penalty"] = float(x[2:])

        if "cash" in parts:
            cash = 0.2

        # mt0.5: seconds per move when there is no clock (timed search)
        movetime = next((float(x[2:]) for x in parts if x[:2] == "mt"
                         and x[2:3].isdigit()), 1.0)

        # coop3: opponents in the tree lean 0.3 of the way toward helping us
        coop = next((int(x[4:]) / 10 for x in parts if x[:4] == "coop"
                     and x[4:5].isdigit()), 0.0)

        if save_default:
            weights.setdefault("material_weight", 1.0)
            weights.setdefault("temperature", 14.0)

        if weights:

            params = PlacementParams(**weights)

        parts = [
            x for x in parts
            if x not in ("prune", "noprune", "par", "tiered", "notiered",
                         "ev2", "time2", "qfast", "noqfast", "instant",
                         "noinstant", "book", "cheap", "time3", "qsee", "noqsee", "chkext", "qevade", "noqevade", "nosavenew", "fork", "exactend", "coopmate", "save", "saveall", "nosave", "tm2", "notm2", "nobook", "cash", "recheck", "noescape", "savenew", "native", "nonative", "ttmove", "rootprune", "oppm", "oppm2", "oppmseat", "oppmpair", "savecap", "book2", "legalx", "noclaim", "matenet", "threat", "fastwin", "crit", "vary", "fastopen", "bookvary", "margin", "reserve", "keepmat", "lateok")
            and not (x.startswith("saved") and x[5:].isdigit())
            and not x.startswith(("forkfar", "forkoff", "forkdef", "mate1", "pawnadv"))
            and not (x.startswith("mind") and x[4:].isdigit())
            and not x.startswith("beam") and not x.startswith("sched")
            and not (x.startswith("rcap") and x[4:5].isdigit())
            and not (x.startswith("cash") and x[4:5].isdigit())
            and not (x[:2] in ("kc", "kp", "mt") and x[2:3].isdigit())
            and not (x.startswith("hang") and x[4:5].isdigit())
            and not (x.startswith("mat") and x[3:4].isdigit())
            and not (x.startswith("temp") and x[4:5].isdigit())
            and not (x.startswith("dev") and x[3:4].isdigit())
            and not (x.startswith("len") and x[3:4].isdigit())
            and not (x.startswith("bud") and x[3:4].isdigit())
            and not (x.startswith("sw") and x[2:3].isdigit())
            and not (x.startswith("cp") and x[2:3].isdigit())
            and not (x.startswith("coop") and x[4:5].isdigit())
        ]
        timed = bool(parts) and parts[0] == "auto"
        nums = [int(x) for x in (parts[1:] if timed else parts)]

        if timed:
            depth, rest = 2, nums
        else:
            depth, rest = (nums[0] if nums else 2), nums[1:]

        qdepth = rest[0] if rest else (2 if timed else DEFAULT_QDEPTH)
        qbreadth = rest[1] if len(rest) > 1 else 3
        evaluator = "placement" if kind == "placement" else "classic"
        def make(seed):
            bot = build(seed)
            # `oppm2`: two replies modelled (depth >= 4); `oppmseat`: the seat term
            bot.oppm_two = oppm_two
            bot.oppm_seat = oppm_seat
            bot.oppm_pair = oppm_pair

            return bot

        build = lambda seed: SearchPlayer(
            depth, seed, evaluator=evaluator, qdepth=qdepth,
            qbreadth=qbreadth, timed=timed, prune=prune,
            parallel=parallel, tiered=tiered, beam=beam,
            beam_schedule=schedule, params=params, movetime=movetime, think_hard=think_hard,
            quick_q=quick_q, instant=instant, book=book,
            cheap=cheap,
            time3=time3, qsee=qsee, chkext=chkext, coop=coop,
            qevade=qevade, coopmate=coopmate, savethreat=savethreat, save_depth=save_depth, tm2=tm2,
            game_length=game_length, partial=partial, escape=escape, budget_scale=budget_scale, ratio_cap=ratio_cap, cash=cash, save_weight=save_weight, native=use_native, mate1=mate1, tt_move=tt_move, legal_exchange=legal_exchange, no_claim=no_claim, root_prune=root_prune, oppm=oppm, min_depth=min_depth, save_cap=save_cap, book2=book2, matenet=matenet, threat=threat, fastwin=fastwin, crit=crit, vary=vary, fastopen=fastopen, bookvary=bookvary, margin=margin, reserve=reserve, keepmat=keepmat,
            save_new=save_new, fork=fork, fork_far=fork_far,
            fork_off=fork_off, fork_def=fork_def,
        )

        return make
    if kind == "hunter" and arg:
        return lambda seed: Hunter(seed, target=arg)

    if kind in REGISTRY:
        if arg.strip().lower() in ("nb", "noback"):
            # no shuffling back and forth (ProfileBot.backtrack_penalty)
            def no_back(seed, kind=kind):
                player = REGISTRY[kind](seed)
                player.backtrack_penalty = 2.0

                return player

            return no_back

        return lambda seed: REGISTRY[kind](seed)

    if kind in LONG_NAMES:
        return lambda seed: REGISTRY[LONG_NAMES[kind]](seed)

    raise ValueError(
        f"unknown player {spec!r}: use random, greedy, search:N, placement:N "
        "or a personality (py tools/play.py --list shows them all)"
    )