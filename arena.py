"""
Arena: play full clocked games between players and summarize results.

from foursight.arena import RandomPlayer, SearchPlayer, play_game

    outcome = play_game(
        {Color.RED: SearchPlayer(2), Color.BLUE: RandomPlayer(1), ...},
        TimeControl.parse("1|7"),
    )
    outcome.result.placements

A player is any object with  choose(match, clock_info) -> Decision.
Thinking time is wall-clock time unless the Decision carries `elapsed`
(used by tests and by simulations that should not depend on speed).
"""

import random
import math
import time
import warnings
from dataclasses import dataclass

from foursight import forks, native
from foursight.blunders import (
    _points, coop_mate_threat, exchange_loss, exposed_loss)
from foursight.clock import Clocks
from foursight.book import BOOK_PLIES
from foursight.endgame import mating_bonus
from foursight.match import Match, move_key
from foursight.matesearch import mating_move
from foursight.pgn import format_pgn
from foursight.pieces import Color, PieceType
from foursight.ordering import order_tiered
from foursight.rules import generate_all_legal_moves, is_in_check, is_square_attacked
from foursight.scoring import ScoringRules
from foursight.search import (
    SearchTimeout, mated_by_last_move, order_moves, play_and_search, search,
)
from foursight.searchstats import SearchStats
from foursight.transposition import TranspositionTable
from foursight.treerules import repetition_key
from foursight.zobrist import compute_hash

SEATS = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)


@dataclass
class Decision:
    action: object              # a Move, "resign" or "claim_win"
    elapsed: float | None = None    # seconds to charge instead of wall clock


@dataclass
class ClockInfo:
    remaining: dict             # Color -> seconds left
    increment: float


@dataclass
class Outcome:
    match: Match
    clocks: Clocks | None
    players: dict
    time_control: object = None
    early_ply: int | None = None    # where a `stop` test first held
    search_log: list = None         # per move: (ply, color, remaining, used,
                                    #  last_search) of players that report it

    @property
    def result(self):
        return self.match.result

    def names(self):
        return {
            color: display_name(player)
            for color, player in self.players.items()
        }

    def chesscom(self, names=None, game_id=None):
        """The same game in the form chess.com opens (foursight.chesscom)."""
        from foursight.chesscom import convert_text

        return convert_text(
            self.pgn(names=names, game_id=game_id),
            names=names or self.names(), time_control=self.time_control)

    def pgn(self, names=None, elos=None, game_id=None):
        """The game record (see foursight.pgn)."""
        return format_pgn(
            self.match,
            names=names or self.names(),
            elos=elos,
            time_control=self.time_control,
            game_id=game_id,
            search_log=self.search_log,
        )


# -------------------------------------------------------------------
# Players
# -------------------------------------------------------------------

class RandomPlayer:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def choose(self, match, clock_info):
        moves = sorted(match.legal_moves(), key=move_key)
        return Decision(self.rng.choice(moves))


class GreedyPlayer:
    """Takes the most valuable capture available, else a random move."""

    name = "Greedy"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def choose(self, match, clock_info):
        if match.worth_claiming(match.turn):
            return Decision("claim_win")

        board = match.game.board
        points = match.rules.capture_points
        moves = sorted(match.legal_moves(), key=move_key)

        def gain(move):
            victim = board.piece_at(move.to_square)

            if victim is None or victim.zombie:
                return 0

            return points[victim.type]

        best = max(gain(m) for m in moves)
        pool = [m for m in moves if gain(m) == best]

        return Decision(self.rng.choice(pool))


def move_budget(remaining, increment, own_moves_played, length=35,
                floor=10):
    """
    Seconds to think about one move: an even share of what is left (the
    game is assumed to last about `length` moves each, never fewer than
    `floor` more) plus most of the increment, never more than 40% of the
    clock and always leaving a small reserve for overhead.
    """
    moves_left = max(floor, length - own_moves_played)
    budget = remaining / moves_left + 0.9 * increment
    budget = min(budget, 0.4 * remaining)
    reserve = min(1.0, 0.1 * remaining)

    return max(0.0, min(budget, remaining - reserve))


def time_factor(game, moves, ply, threatened_extra=False):
    """
    How much of the usual move budget this position deserves: more when
    something is going on (in check, a capture to look at), less in a quiet
    opening where nearly any developing move is fine.
    """
    me = game.turn

    if is_in_check(game.board, me):
        return 1.5

    if any(
        m.captured_piece is not None and not m.captured_piece.zombie
        for m in moves
    ):
        return 1.3

    if threatened_extra and any(
        p.type not in (PieceType.KING, PieceType.PAWN) and not p.zombie
        and any(is_square_attacked(game.board, p.square, c)
                for c in game.active_players if c != me)
        for p in game.board.pieces_of_color(me)
    ):
        return 1.3                      # one of my pieces is under attack

    return 0.6 if ply < 24 else 1.0


# Below this many seconds for a move, run the instant fallback pass first.
INSTANT_BELOW = 0.6


# Stop deepening once the same move has won this many depths in a row and
# this share of the budget is spent (another ply rarely changes it).
STABLE_DEPTHS = 3
STABLE_SHARE = 0.5


# tm2: a position is open while the two best moves are this close (places),
# clear when the best leads by this much; the bank of unused seconds is
# capped at this many move budgets.
TM2_CLOSE = 0.15
TM2_CLEAR = 0.5
TM2_BANK_CAP = 2.0
# Share of a sure fork's points that count (forks.py), measured on the 80
# saved endgame games: a move that allowed a sure fork was followed by a free
# loss in 30% of cases (5% otherwise), and a move that made one was followed
# by 3.1 points of captures (0.6 otherwise) against 3.4 forecast.
FORK_OFF = 0.7
FORK_DEF = 0.3

MAX_TABLE_ENTRIES = 400_000     # then the table starts again


class SearchPlayer:
    """
    Max^n search.

    Fixed depth (default): `depth` plies, as long as that takes.

    timed=True: iterative deepening. Searches 1 ply, then 2, 3 ... up to
    `max_depth`, and plays the best move of the last depth that finished
    before the time ran out. The time per move comes from the clock
    (move_budget) or, without clocks, from `movetime` seconds. A depth
    is only started when the one before it suggests it can finish.

    evaluator="classic" uses evaluation.py; "placement" uses
    placement.py (expected finishing place) with `params`
    (a PlacementParams, default values if None).
    qdepth/qbreadth: capture resolution at the leaves (see search.quiesce).
    prune=True leaves out obvious blunders (see foursight.blunders).
    mate_seconds: when only two players are left and the other has a lone
    king, the move comes from a two-player mating search (see
    foursight.matesearch) that thinks at most this long (0 = off).
    tiered=True orders moves by foursight.ordering (checkmates, captures,
    checks, ...) at every node; beam=N then searches only the first N
    moves of each node below the root.
    parallel=N spreads the root moves over N processes (see
    parallel_search.ClockedSearcher; call close() when done, and guard the
    script with `if __name__ == "__main__":` on Windows).
    """

    def __init__(self, depth=2, seed=0, evaluator="classic", params=None,
                 qdepth=0, rules_in_search=None, qbreadth=3,
                 timed=False, max_depth=8, movetime=1.0,
                 timer=time.perf_counter, prune=False, parallel=None,
                 tiered=False, beam=None, mate_seconds=1.0, mate_depth=8,
                 keep_table=False, beam_schedule=None, think_hard=False,
                 quick_q=False, cheap=False, time3=False, instant=False,
                 book=None, qsee=False, chkext=0, coop=0.0, qevade=False,
                 coopmate=False, savethreat=False, save_depth=1, tm2=False,
                 game_length=35, partial=False, escape=True,
                 budget_scale=1.0, save_weight=None, save_new=False,
                 fork=False, fork_far=None, fork_off=None, fork_def=None,
                 ratio_cap=None, cash=0.0, native=False, mate1=0.0, tt_move=False, legal_exchange=False, no_claim=False, root_prune=False,
                 oppm=False, min_depth=0, save_cap=False, book2=False, matenet=False, threat=False, fastwin=False, crit=False, vary=False, fastopen=False, bookvary=None, margin=False, reserve=False, keepmat=False):
        # Spec token `mind3`: never stop deepening on the time PREDICTION before
        # depth `min_depth` is done while under half the budget has been used
        # (the real timeout still applies). Melee game 2: depth 2 took 0.43 s,
        # the predictor guessed 13 s for depth 3, and the search stopped at d2
        # with Qxb6 on top (d3+ rates it 0.15 places worse).
        self.min_depth = min_depth
        self.reserve = reserve
        # Spec token `matenet`: root bonus for moves that start a forcing
        # mate of the next player (foursight.matenet), scaled by how often the
        # plan survives one move of each other opponent.
        self.matenet = matenet
        # Spec token `threat`: root bonus for QUIET moves after which most
        # replies of the next player lose to a forcing mate (foursight.threat),
        # only among moves within THREAT_MARGIN of the best.
        self.threat = threat
        # Spec token `fastwin`: among moves that all win outright, play the
        # one that wins at the shallowest search depth (mate in 1 before the
        # mates in 2, as an engine shows them), and do not let the overlays
        # (savethreat, book) mark a forced win down.
        self.fastwin = fastwin
        # Spec token `crit` (on a clock only): bank time in quiet positions
        # (a quarter less than the usual budget when nothing is attacked or
        # capturable) and spend it where the pick has just changed at a depth
        # below CRIT_DEPTH: such a search may run to 60% of the clock (never
        # more than three times the budget) so the depth-5 horizon is reached.
        self.crit = crit
        # Spec token `vary`: in the first VARY_PLIES plies, among root moves
        # within VARY_MARGIN places of the best (exact, no forced win) play a
        # random one, from an unseeded generator, so repeated games diverge.
        self.vary = vary
        # Spec token `margin`: among moves tied as forced wins (fastwin),
        # prefer the ones that leave none of my pieces en prise, then the
        # quickest. Without it a won position is played as a tie: the search
        # cannot tell a mate from a queen thrown away on a repetition draw.
        self.margin = margin
        # Spec token `keepmat`: among moves the search rates level (within
        # KEEPMAT_TIE places; typically a locked place, where nothing changes
        # the expected place), prefer the one that leaves the fewest of my
        # pieces en prise, then the bigger capture. The opponent can still
        # blunder and the points count in Melee, so material is not free.
        self.keepmat = keepmat
        # Spec token `bookvary`: the opening, played the way strong players
        # play it. In a quiet position during the first BOOKVARY_MOVES own
        # moves, among the moves the search rates within BOOKVARY_MARGIN of
        # the best at BOTH of its last two depths, one is drawn with
        # probability proportional to how often strong players made it after
        # the same own earlier moves (foursight.book, book2's table). Nothing
        # in the pool played by them: `vary`'s uniform pool if that is on,
        # else the search's own pick.
        self.bookvary = bookvary
        self.vary_rng = random.Random()
        self.vary_used = 0
        # Spec token `fastopen` (on a clock): in a quiet opening position
        # (first FASTOPEN_PLIES plies, nothing in check, capturable or
        # attacked) think for at most FASTOPEN_SECONDS, ignoring mindN and the
        # crit extension: the opening is flat, the seconds are worth more in
        # the middlegame.
        self.fastopen = fastopen
        self.crit_used = False
        self._net_cache = None
        # Spec token `savecap`: the savethreat penalty for material left
        # exposed is reduced by the value of the piece the move captures (a
        # move that takes a queen is not marked down for a knight left
        # attacked; melee game 2, Nxb6 against fxg4).
        self.save_cap = save_cap
        # Spec token `book2`: in the first BOOK2_MOVES own moves the book's
        # bonus is the chance that strong players made the move after this
        # seat's own earlier moves (foursight.book, Book.bonus_own) instead of
        # the flat count of the move anywhere in the openings, which gives the
        # same bonus to about twenty moves of any position.
        self.book2 = book2
        self.mate1 = mate1              # see _mate1_adjust
        # Experimental, native only (spec token `oppm`): the final root scores
        # become expectations over the next player's replies, weighted by the
        # human-move model (foursight.oppmodel), see _oppm_rescore.
        self.oppm = oppm
        self.oppm_calls = 0             # decisions rescored
        self.oppm_fallbacks = 0         # asked for, but not possible / out of time
        self.oppm_changed = 0           # the chosen move differs from max-n
        self.last_raw = None            # raw (no overlay) scores of the last root search
        self.tt_move = tt_move          # native search only, see Game.tt_move
        self.legal_exchange = legal_exchange    # see Game.legal_exchange
        self.no_claim = no_claim                # see Game.no_claim
        # Experimental, native only (spec token `rootprune`): in a two-player
        # position the root moves after the first are searched with the inner
        # cutoff, so some moves are cut off: their number is not their score,
        # only a sign that they are below the best exact one (_bounds_allowed).
        self.root_prune = root_prune
        self.last_exact = None          # per move of the last root search: exact?
        self.rp_calls = 0               # root searches that were allowed bounds
        self.rp_bounds = 0              # moves that were cut off
        self.rp_reruns = 0              # searches redone exactly (see _cuts_safe)
        self.native = native            # compiled search core (foursight.native)
        self._ng = None
        self._native_q = None
        self.native_calls = 0       # root searches done by the library
        self.python_calls = 0       # ... and by the Python search
        self.native_nodes = 0       # nodes of the library's root searches
        self.cash = cash                # see _cash_adjust
        self.ratio_cap = ratio_cap      # cap on the growth predicted per depth
        if save_weight is not None:
            self.SAVE_WEIGHT = save_weight  # points of exposed material, in places
        self.save_new = save_new            # also penalise exposure a move creates
        self.fork = fork                    # sure forks, for and against (foursight.forks)
        self.fork_far = forks.FAR_WEIGHT if fork_far is None else fork_far
        self.fork_off = FORK_OFF if fork_off is None else fork_off
        self.fork_def = FORK_DEF if fork_def is None else fork_def
        self._fork_cache = {}
        self.budget_scale = budget_scale  # times the move budget from the clock
        self.escape = escape            # quiescence: the threatened piece runs
        self.partial = partial          # use leftover time on the top moves
        self.game_length = game_length  # moves each the clock is spread over
        self.depth = depth
        self.book = book                # foursight.book.Book, or None
        self.qdepth = qdepth
        self.qbreadth = qbreadth
        self.timed = timed
        self.prune = prune
        self.tiered = tiered
        self.beam = beam
        self.beam_schedule = beam_schedule  # e.g. (8, 6, 4, 3)
        self.think_hard = think_hard    # more time when a piece is attacked
        self.cheap = cheap
        self.time3 = time3              # see _choose_timed
        self.quick_q = quick_q          # cheap capture order in quiescence
        self.qsee = qsee                # quiescence skips losing captures
        self.chkext = chkext            # plies added through checks (0 = off)
        self.qevade = qevade            # quiescence: a checked player may not pass
        self.SAVE_MAX_DEPTH = save_depth
        # tm2: spend the time where the move is still open (see _choose_timed)
        self.tm2 = tm2
        self.bank = 0.0
        self.savethreat = savethreat    # depth 1: a piece already attacked is saved
        self.coopmate = coopmate        # root: avoid mates two opponents can make
        self.coop = coop                # opponents lean toward helping the root player
        self.keep_table = keep_table    # placement: keep the table between moves
        self._table = None
        self._table_ply = None
        self.parallel = parallel        # None, or the number of processes
        self.mate_seconds = mate_seconds    # 0 = never use the mate search
        self.mate_depth = mate_depth
        self.searcher = None
        self.max_depth = max_depth
        self.movetime = movetime
        self.timer = timer
        self.last_search = None     # what the last choose() did (diagnostics)
        self.depth_hist = {}        # depth reached -> searches (timed play)
        self.instant = instant
        # Scoring the multi-check bonus and insufficient-material draws
        # inside the search only matters to the placement evaluation.
        self.rules_in_search = (
            evaluator == "placement" if rules_in_search is None
            else rules_in_search
        )
        self.evaluator = evaluator
        self.params = params
        label = "Placement" if evaluator == "placement" else "Search"
        how = "timed" if timed else f"depth {depth}"
        self.name = f"{label}({how}" + (
            f", q{qdepth})" if qdepth else ")"
        )
        self.rng = random.Random(seed)

    def _table_for(self, match):
        """
        The transposition table for this move (kept between moves only if
        keep_table; it is off by default because it never paid off: after
        the opponents' replies the new root is 4 plies deeper in the old
        tree, so the old entries are too shallow to be reused, and in
        measured timed play there were 0 hits). With the placement
        evaluator the key holds the position AND everybody's points, and
        results that depend on the repetition or 50-move history are never
        stored, so what was learned on an earlier move of the same game is
        still true and saves work now (the positions after the opponents'
        replies were often searched already). Other evaluators, a new game
        (the ply count went back) or a table that has grown too big start
        again.
        """
        if (
            not self.keep_table or self.evaluator != "placement"
            or self._table is None or self._table_ply is None
            or match.ply < self._table_ply
            or len(self._table.table) > MAX_TABLE_ENTRIES
        ):
            self._table = TranspositionTable()

        self._table_ply = match.ply

        return self._table

    def _prepare(self, match):
        """Tell the game what the search should see of the score/rules."""
        game = match.game

        game.tt = self._table_for(match)
        game.search_stats = SearchStats()

        game.evaluator = self.evaluator
        game.eval_params = self.params
        game.points = dict(match.points)
        game.capture_points = dict(match.rules.capture_points)
        game.rules_in_search = self.rules_in_search
        game.q_depth = self.qdepth
        game.q_breadth = self.qbreadth
        game.quick_q_order = self.quick_q
        game.q_filter = self.qsee
        game.chk_ext = self.chkext
        game.ext_used = 0
        game.coop = self.coop
        game.q_evade = self.qevade
        game.cheap_order = self.cheap
        game.check_points = {
            2: match.rules.double_check_points,
            3: match.rules.triple_check_points,
        }
        game.draw_points = match.rules.draw_points
        game.deadline = None
        game.prune_blunders = self.prune
        game.escape_threats = self.prune and self.escape
        game.tiered_ordering = self.tiered
        game.beam = self.beam
        game.beam_schedule = self.beam_schedule
        game.tt_move = self.tt_move
        game.legal_exchange = self.legal_exchange
        game.no_claim = self.no_claim
        game.root_len = len(game.history)
        game.feature_cache = {}         # ordering features, this search only

        # The rules the placement search sees besides captures.
        rules = match.rules
        game.insufficient_draw = rules.insufficient_material_draw
        game.rep_counts = dict(match._seen)
        game.rep_limit = rules.repetition_draw
        game.anchor = match._anchor
        game.anchor_count = match._anchor_count
        game.no_progress_limit = rules.no_progress_draw_moves
        game.claim_lead = rules.claim_win_lead
        game.live_king_points = rules.live_king_points
        game.walking = list(match.walking)
        game.walking_kings_move = rules.walking_kings_move
        game.walking_stalemate_pool = rules.walking_king_stalemate_pool

    def _budget(self, match, clock_info):
        """Seconds for this move, or None for no limit."""
        if clock_info is not None and clock_info.remaining:
            remaining = clock_info.remaining[match.turn]
            budget = move_budget(
                remaining, clock_info.increment,
                match.ply // max(len(match.game.active_players), 1),
                self.game_length, max(10, round(0.4 * self.game_length)),
            )

            if self.budget_scale != 1.0:
                # a bigger share of the clock, with the same reserve and cap
                budget = min(budget * self.budget_scale, 0.4 * remaining,
                             max(0.0, remaining - 1.0))

            return budget

        return self.movetime

    def _native_sync(self, game):
        """Hand the position to the compiled search (None of this when the
        library is missing or the settings are not the ones it implements:
        the Python search runs instead)."""
        if not native.available():
            if self.native is True and not getattr(SearchPlayer, "_warned", False):
                SearchPlayer._warned = True
                warnings.warn("native library not built; searching in Python")

            return

        if native.unsupported(game) is not None:
            return

        if self._ng is None:
            self._ng = native.NativeGame(game)

        self._ng.sync(game)
        self._native_q = game.q_depth

    def _score_root_native(self, game, moves, depth, bounds=False):
        seconds = 0.0

        if game.deadline is not None:
            seconds = max(game.deadline - time.perf_counter(), 1e-6)

        scores, stats = self._ng.score_root(moves, depth, seconds, bounds)
        self.last_exact = self._ng.last_exact
        self.native_calls += 1
        self.native_nodes += stats.get("nodes", 0)
        st = game.search_stats

        for name, value in stats.items():
            if hasattr(st, name):
                setattr(st, name, value)

        if scores is None:
            raise SearchTimeout()

        if bounds:
            self.rp_calls += 1

            if self.last_exact is not None:
                self.rp_bounds += self.last_exact.count(False)

        return scores

    def _score_root(self, game, moves, depth, bounds=False):
        """Score for the mover of each root move, searching `depth` plies.
        An obvious blunder (see foursight.blunders) scores minus infinity,
        unless every move is one."""
        me = game.turn
        game.root_color = me
        game.root_ply = len(game.history)
        self.last_exact = None

        if self._native_q is not None and game.q_depth == self._native_q:
            return self._score_root_native(game, moves, depth, bounds)

        self.python_calls += 1
        prune = game.prune_blunders and not is_in_check(game.board, me)
        vetoed = self._coop_vetoes(game, moves) if prune else set()

        if self.searcher is not None:
            scores = self.searcher.score_root(
                game, moves, depth, self._deadline_epoch
            )
            scores = [float("-inf") if id(m) in vetoed else s
                      for m, s in zip(moves, scores)]

            if vetoed and max(scores) == float("-inf"):
                return self.searcher.score_root(
                    game, moves, depth, self._deadline_epoch
                )

            return scores

        scores = []

        for move in moves:
            if id(move) in vetoed:
                scores.append(float("-inf"))
                continue

            position = play_and_search(game, move, max(depth - 1, 0), prune)

            scores.append(
                float("-inf") if position is None
                else position.players[me].total()
            )

        if prune and max(scores) == float("-inf"):
            return self._score_root_all(game, moves, depth)

        return scores

    def _coop_vetoes(self, game, moves):
        """Ids of the root moves after which two opponents can mate us and
        someone has a reason to (see blunders.coop_mate_threat)."""
        if not self.coopmate or len(game.active_players) < 3:
            return set()

        found = set()

        for move in moves:
            game.make_move(move)

            try:
                if coop_mate_threat(game, move):
                    found.add(id(move))
            finally:
                game.undo_move()

        return found

    # Points of score taken off a move for each time the position it leads
    # to has already been played, while we are trying to checkmate a lone
    # king (a repeated position is progress lost, and a repetition draw
    # throws away the 20 points of the mate).
    REPEAT_PENALTY = 0.3

    # Expected place a point of material is worth (about 3 opponents'
    # logistic slope at the placement temperature of 10).
    SAVE_WEIGHT = 0.075
    SAVE_MIN_LOSS = 2
    SAVE_MAX_DEPTH = 1          # the rule applies at depths up to this

    def _save_threatened(self, game, moves, scores):
        """A depth-1 search cannot see a capture coming back at a piece that
        was already under attack, so every move that ignores it looks as
        good as one that saves it. Take off the points still exposed."""
        me = game.turn

        if not self.save_new and exposed_loss(game, me) < self.SAVE_MIN_LOSS:
            return scores

        adjusted = []

        for move, score in zip(moves, scores):
            if score == float("-inf"):
                adjusted.append(score)
                continue

            taken = move.captured_piece

            gain = (game.capture_points[taken.type]
                    if self.save_cap and taken is not None and not taken.zombie
                    else 0)

            game.make_move(move)

            try:
                left = exposed_loss(game, me)

                # a checkmate is worth more than any piece left behind
                if left and self.save_new and mated_by_last_move(game, me):
                    left = 0
            finally:
                game.undo_move()

            adjusted.append(score - self.SAVE_WEIGHT * max(left - gain, 0))

        return adjusted

    def _fork_adjust(self, game, moves, scores):
        """Search depth 1-2 does not see a fork: the material is won three
        plies after the move. Add what a move is sure to win with a fork
        (foursight.forks), take off what it lets an opponent win with one.

        A move that checkmates keeps its score, and no other move may be
        lifted above the best of them that the search already ranked below
        it: expected places saturate near a win, so a fixed bonus per point
        (the first A/B did that) can outweigh a mate.

        The danger part is most of the cost (about 50 ms), so it is worked
        out best-first and stops as soon as no move left could still come
        out on top: the danger only ever takes points off, so a move whose
        score with the fork bonus is already below the best adjusted score
        can stay as it is. Everything is cached per move for the whole
        choose()."""
        me = game.turn
        weight = self.SAVE_WEIGHT
        before = None
        upper = []
        entries = []
        mating = []

        for move, score in zip(moves, scores):
            if score == float("-inf"):
                upper.append(score)
                entries.append(None)
                continue

            key = (game.board.hash, game.turn, move.from_square,
                   move.to_square, move.promotion)
            entry = self._fork_cache.get(key)

            if entry is None:
                game.make_move(move)

                try:
                    mate = bool(mated_by_last_move(game, me))
                finally:
                    game.undo_move()

                if before is None:
                    before = {v: forks.targets_now(game, me, v)
                              for v in game.active_players if v is not me}

                gain = 0.0 if mate else forks.fork_gain(
                    game, me, move, self.fork_far, before)
                entry = self._fork_cache[key] = [gain, 0.0 if mate else None,
                                                 mate]

            entries.append(entry)

            if entry[2]:
                mating.append(score)
                upper.append(score)
            else:
                upper.append(score + weight * self.fork_off * entry[0])

        order = sorted(range(len(moves)), key=lambda i: -upper[i])
        adjusted = list(upper)
        best = float("-inf")

        for i in order:
            if upper[i] == float("-inf") or upper[i] < best:
                break

            entry = entries[i]

            if entry[1] is None:
                move = moves[i]
                game.make_move(move)

                try:
                    entry[1] = forks.fork_danger(game, me, self.fork_far)
                finally:
                    game.undo_move()

            adjusted[i] = upper[i] - weight * self.fork_def * entry[1]
            best = max(best, adjusted[i])

        if mating:
            ceiling = max(mating) - 1e-9

            for i, entry in enumerate(entries):
                if entry is not None and not entry[2] \
                        and scores[i] < max(mating):
                    adjusted[i] = min(adjusted[i], ceiling)

        return adjusted

    CASH_MIN_POINTS = 3
    CASH_SKIP_ABOVE = -1.12     # scores this good are mates or sure wins

    def _cash_adjust(self, game, moves, scores):
        """Take a sure win now. The quiescence search lets a player who
        threatens a piece capture it at the leaf, so a quiet move that keeps
        a free capture on the board scores the same as taking the piece, and
        the bot can put the capture off for ten moves (arena 24, game 1:
        the piece may escape, or its owner be mated so it stops scoring).
        A move that captures a piece for a net gain of 3 or more points
        (the exchange on that square counted), and scores within
        `self.cash` places of the best move, is lifted to just above the best score (never
        past it by more than a hair, so a mate keeps priority)."""
        finite = [s for s in scores if s != float("-inf")]

        if not finite:
            return scores

        best = max(finite)

        if best > self.CASH_SKIP_ABOVE:
            return scores

        me = game.turn
        adjusted = list(scores)

        for i, (move, score) in enumerate(zip(moves, scores)):
            piece = move.captured_piece

            if (piece is None or score == float("-inf") or piece.zombie
                    or piece.type is PieceType.KING
                    or score >= best or score < best - self.cash
                    or _points(game, piece) < self.CASH_MIN_POINTS):
                continue

            game.make_move(move)

            try:
                taker = game.board.piece_at(move.to_square)
                net = _points(game, piece) - (
                    exchange_loss(game, move.to_square, taker, me)
                    if taker is not None else 0)
            finally:
                game.undo_move()

            if net >= self.CASH_MIN_POINTS:
                adjusted[i] = best + 1e-6

        return adjusted

    MATE1_SURE = -1.02      # best scores above this are sure wins (place ~1)

    def _mate1_adjust(self, game, moves, scores):
        """Finish the game. When the position is a sure win every move
        scores about -1.000 and a checkmate ties with quiet moves that win
        later (arena 25 game 32: Red, a bot with four mates in one on the
        board, played none for 60 moves; the search preferred a quiet move
        by 0.0009). A move that checkmates someone and scores within
        `self.mate1` places of the best move is lifted to just above it."""
        finite = [s for s in scores if s != float("-inf")]

        if not finite:
            return scores

        best = max(finite)

        if best < self.MATE1_SURE:
            return scores

        me = game.turn
        adjusted = list(scores)

        for i, (move, score) in enumerate(zip(moves, scores)):
            if score == float("-inf") or score >= best \
                    or score < best - self.mate1:
                continue

            game.make_move(move)

            try:
                mates = bool(mated_by_last_move(game, me))
            finally:
                game.undo_move()

            if mates:
                adjusted[i] = best + 1e-6

        return adjusted

    NET_P_MAX = 0.45                # chance a robust net (>= 0.8) really finishes
    NET_K_FACTOR = {2: 1.0, 3: 0.7, 4: 0.6}

    def _net_adjust(self, game, moves, scores):
        """Lift the moves that start a forcing mate (foursight.matenet) toward
        the value of the mate, by the chance the plan works: the others get
        moves too, so the share that survive one interfering move of each
        other opponent (robustness) is what is believed. Measured on 131
        human games: nets with robustness under 0.7 were followed by the
        mate 12% of the time, 0.7 and above 47% (1.4% at any position)."""
        from foursight import matenet as mn
        from foursight.search import evaluate_mate

        me = game.turn
        key = (game.board.hash, me, len(game.history))

        if self._net_cache is None or self._net_cache[0] != key:
            found = []

            for move, k, target in mn.find_nets(game, me):
                rb = mn.robustness(game, me, move, k, target)

                if rb is not None:
                    found.append((move, k, target, rb))

            self._net_cache = (key, found)
            self.net_found = len(found)

        found = self._net_cache[1]

        if not found:
            return scores

        adjusted = list(scores)

        for move, k, target, rb in found:
            p = (self.NET_P_MAX * min(1.0, max(0.0, (rb - 0.5) / 0.3))
                 * self.NET_K_FACTOR.get(k, 0.5))

            if p <= 0:
                continue

            game.make_move(move)
            game.undo_move()                    # (the move object is valid)
            value = evaluate_mate(game, me, [target]).players[me].total()

            for i, m in enumerate(moves):
                if (m.from_square == move.from_square
                        and m.to_square == move.to_square
                        and m.promotion == move.promotion
                        and scores[i] != float("-inf")
                        and value > scores[i]):
                    adjusted[i] = scores[i] + p * (value - scores[i])

        return adjusted

    THREAT_P = 0.30                 # chance a full threat (share 1.0) really finishes
    THREAT_MARGIN = 0.15            # only moves this close to the best are lifted
    THREAT_MIN_SHARE = 0.5
    THREAT_TOP = 6
    CRIT_DEPTH = 5
    CRIT_QUIET = 0.75
    CRIT_MAX = 16.0          # a crit extension never runs past this many seconds
    VARY_PLIES = 32
    BOOKVARY_MOVES = 8
    BOOKVARY_MARGIN = 0.05
    RESERVE_BELOW = 60.0     # reserve: seconds on the clock under which quiet moves skip mindN
    BOOKVARY_MIN = 0.02      # a move strong players play less often is left to the search
    VARY_MARGIN = 0.03
    FASTOPEN_PLIES = 32
    FASTOPEN_SECONDS = 2.5
    WIN_RAW = -1.02                 # raw score of a forced outright win is about -1.00
    THREAT_MIN_DEPTH = 4            # shallower scores are too noisy to gate on
    THREAT_DIST = {1: 1.0, 2: 0.7, 3: 0.5}    # others move in between

    def _threat_adjust(self, game, moves, scores):
        """Lift quiet moves that leave the next player with few safe replies
        (foursight.threat) toward the value of the mate, scaled by the share
        of replies that lose. A tie-break toward mating threats: only the
        moves within THREAT_MARGIN of the best score, the best THREAT_TOP of
        them, are looked at."""
        from foursight import threat as th
        from foursight.search import evaluate_mate

        me = game.turn
        order_p = list(game.active_players)

        if me not in order_p:
            return scores

        pos = order_p.index(me)
        targets = [(order_p[(pos + d) % len(order_p)], d)
                   for d in range(1, len(order_p))]
        finite = [s for s in scores if s != float("-inf")]

        if not finite:
            return scores

        best = max(finite)
        order = sorted((i for i, s in enumerate(scores)
                        if s != float("-inf") and s >= best - self.THREAT_MARGIN),
                       key=lambda i: -scores[i])[:self.THREAT_TOP]
        adjusted = list(scores)
        self.threat_shares = {}
        key = (game.board.hash, me, len(game.history))

        if getattr(self, "_threat_cache", None) is None or self._threat_cache[0] != key:
            self._threat_cache = (key, {})

        cache = self._threat_cache[1]

        def share_of(move, target):
            k = (move.from_square, move.to_square, move.promotion, target)

            if k not in cache:
                cache[k] = th.threat_share(game, me, move, target)

            return cache[k]

        if len(order) < 2:
            return scores

        # A threat that every candidate keeps (a bare king that is mated
        # whatever I play) is not a reason for any of them: subtract the
        # lowest share among the candidates for the same target.
        base = {}

        for target, d in targets:
            vals = [share_of(moves[i], target) for i in order]
            base[target] = min((v if v is not None else 0.0) for v in vals)

        for i in order:
            top = None                      # (weighted marginal, share, target)

            for target, d in targets:
                share = share_of(moves[i], target)

                if share is None:
                    continue

                marginal = share - base[target]

                if share < self.THREAT_MIN_SHARE or marginal <= 0:
                    continue

                w = marginal * self.THREAT_DIST.get(d, 0.5)

                if top is None or w > top[0]:
                    top = (w, share, target)

            if top is None:
                continue

            w, share, target = top
            value = evaluate_mate(game, me, [target]).players[me].total()
            p = self.THREAT_P * w
            self.threat_shares[(moves[i].from_square, moves[i].to_square)] = (
                round(share, 2), target.name)

            if p > 0 and value > scores[i]:
                adjusted[i] = scores[i] + p * (value - scores[i])

        return adjusted

    def _bounds_allowed(self, game, depth):
        """May this root search cut off the moves that cannot beat the best
        (their numbers are then not scores, see native.score_root)? Not when
        an adjustment below reads the scores as numbers in a way that is not
        a plain per-move addition: fork, cash and mate1 compare and clamp
        them. The additive ones (savethreat, book, repeat penalty) are
        allowed, and checked afterwards (_cuts_safe)."""
        return bool(self.root_prune and not (
            self.fork or self.cash or self.mate1 or self.matenet or self.threat))

    CUT_MARGIN = 0.001      # what a cut-off move's exact score is below the best

    @staticmethod
    def _cuts_safe(raw, final, exact, margin=CUT_MARGIN):
        """After the additive adjustments: can a cut-off move still not be
        the best? Its exact score is at most `best - margin`, and an
        adjustment moves it by `final - raw`; it stays behind when the best
        exact move, adjusted, is above that."""
        kept = [(r, f) for r, f, ok in zip(raw, final, exact) if ok]
        cut = [(r, f) for r, f, ok in zip(raw, final, exact) if not ok]

        if not cut:
            return True

        bound = max(r for r, _ in kept) - margin
        top = max(f for _, f in kept)

        return top > max(bound + (f - r) for r, f in cut)

    def _root_scores(self, game, moves, depth):
        raw = self._score_root(game, moves, depth,
                               self._bounds_allowed(game, depth))
        self.last_raw = raw
        exact = self.last_exact
        scores = self._adjusted(game, moves, depth, raw)

        if exact is not None and not all(exact):
            if self._cuts_safe(raw, scores, exact):
                return scores

            # an adjustment could lift a cut-off move over the best: search
            # them all exactly (the table keeps what was found)
            self.rp_reruns += 1
            raw = self._score_root(game, moves, depth, False)
            self.last_raw = raw
            scores = self._adjusted(game, moves, depth, raw)

        return scores

    def _oppm_rescore(self, game, moves, scores, raw, depth, seconds):
        """Opponent-model scores: for each root move the expectation, over the
        next player's replies weighted by the human-move model, of the value
        (for us) the search finds after that reply. Replies are the legal
        moves of the next player; the model is evaluated on all of them, the
        search values only the first `beam` (tiered order) and the weights are
        renormalised over those; a reply the search rules out as a blunder is
        left out. A move the library does not handle as an ordinary node (mate,
        walking king ...) or that is out (-inf) keeps its max-n score. The
        overlays (savethreat, book, repeat) are carried over as the difference
        between the adjusted and the raw max-n score. Returns the new scores,
        or None when it cannot be done (no library, too shallow, out of time)."""
        from foursight import oppmodel

        if getattr(self, "oppm_two", False) and depth >= 4:
            two = self._oppm_rescore2(game, moves, scores, raw, depth, seconds)

            if two is not None:
                return two

        if (self._native_q is None or self._ng is None
                or not self._ng.has_reply_values() or depth < 3
                or raw is None or len(raw) != len(moves)):
            return None

        model = oppmodel.load()
        me = game.turn
        order = [c for c in Color]
        beam = self.beam or 8
        deadline = time.perf_counter() + seconds if seconds else None
        out = list(scores)

        try:
            for i, move in enumerate(moves):
                if raw[i] == float("-inf") or scores[i] == float("-inf"):
                    continue

                packed = self._ng.pack(move)
                game.make_move(move)

                try:
                    nxt = None
                    j = order.index(me)

                    for step in range(1, 5):
                        c = order[(j + step) % 4]

                        if c in game.active_players:
                            nxt = c
                            break

                    replies = list(generate_all_legal_moves(game, nxt)) if nxt else []

                    if len(replies) < 2 or nxt == me:
                        continue

                    order_tiered(game, replies)
                    left = (None if deadline is None
                            else max(deadline - time.perf_counter(), 1e-3))

                    if deadline is not None and left <= 1e-3:
                        raise TimeoutError("oppm")

                    vals = self._ng.reply_values(packed, replies, depth - 2,
                                                 min(beam, len(replies)),
                                                 left or 0.0)

                    if vals is None:
                        continue

                    probs = model.reply_distribution(
                        game, replies, nxt, len(game.history),
                        [v[1] for v in vals], seat=getattr(self, "oppm_seat", False),
                        pair=getattr(self, "_pair_h", None))
                finally:
                    game.undo_move()

                mi = order.index(me)
                num = den = 0.0

                for k in range(min(beam, len(replies))):
                    v = vals[k][0][mi]

                    if v != v or v == float("-inf") or vals[k][1] == float("-inf"):
                        continue

                    num += probs[k] * v
                    den += probs[k]

                if den > 0:
                    out[i] = num / den + (scores[i] - raw[i])
        except (TimeoutError, SearchTimeout):
            return None

        return out

    def _oppm_rescore2(self, game, moves, scores, raw, depth, seconds, top=4):
        """Like _oppm_rescore, one ply further: the next player's `top` most
        likely replies (by the model) are each followed by the reply of the
        player after them, also weighted by the model, so a term for the
        player ACROSS (seat 2) acts where it happens. Needs depth >= 4. A line
        where the turn comes back to us after the first reply keeps its
        one-reply value. Scores carry the overlays as in _oppm_rescore."""
        from foursight import oppmodel

        if (self._native_q is None or self._ng is None
                or not self._ng.has_reply_values() or depth < 4
                or raw is None or len(raw) != len(moves)):
            return None

        model = oppmodel.load()
        seat = getattr(self, "oppm_seat", False)
        me = game.turn
        beam = self.beam or 8
        deadline = time.perf_counter() + seconds if seconds else None
        out = list(scores)

        def left():
            if deadline is None:
                return 0.0

            r = deadline - time.perf_counter()

            if r <= 1e-3:
                raise TimeoutError("oppm")

            return r

        try:
            for i, move in enumerate(moves):
                if raw[i] == float("-inf") or scores[i] == float("-inf"):
                    continue

                packed = self._ng.pack(move)
                game.make_move(move)
                resync = False

                try:
                    game.next_turn()
                    nxt = game.turn
                    mi = list(Color).index(me)

                    if nxt == me or nxt not in game.active_players:
                        continue

                    replies = list(generate_all_legal_moves(game, nxt))

                    if len(replies) < 2:
                        continue

                    order_tiered(game, replies)
                    vals = self._ng.reply_values(packed, replies, depth - 2,
                                                 min(beam, len(replies)), left())

                    if vals is None:
                        continue

                    p1 = model.reply_distribution(game, replies, nxt, len(game.history),
                                                  [v[1] for v in vals], seat=seat,
                                                  pair=getattr(self, "_pair_h", None))
                    k1 = [k for k in range(min(beam, len(replies)))
                          if vals[k][0][mi] == vals[k][0][mi]
                          and vals[k][0][mi] != float("-inf") and vals[k][1] != float("-inf")]
                    k1.sort(key=lambda k: -p1[k])
                    k1 = k1[:top]
                    num = den = 0.0
                    resync = True
                    self._native_sync(game)

                    for k in k1:
                        r = replies[k]
                        pr = self._ng.pack(r)
                        game.make_move(r)

                        try:
                            game.next_turn()
                            ac = game.turn
                            val = vals[k][0][mi]

                            if ac != me and ac in game.active_players:
                                rep2 = list(generate_all_legal_moves(game, ac))

                                if len(rep2) >= 2:
                                    order_tiered(game, rep2)
                                    v2 = self._ng.reply_values(pr, rep2, depth - 3,
                                                               min(beam, len(rep2)), left())

                                    if v2 is not None:
                                        p2 = model.reply_distribution(
                                            game, rep2, ac, len(game.history),
                                            [v[1] for v in v2], seat=seat,
                                            pair=getattr(self, "_pair_h", None))
                                        n2 = d2 = 0.0

                                        for j in range(min(beam, len(rep2))):
                                            x = v2[j][0][mi]

                                            if x != x or x == float("-inf") or v2[j][1] == float("-inf"):
                                                continue

                                            n2 += p2[j] * x
                                            d2 += p2[j]

                                        if d2 > 0:
                                            val = n2 / d2
                        finally:
                            game.undo_move()

                        num += p1[k] * val
                        den += p1[k]
                finally:
                    game.undo_move()

                    if resync:
                        self._native_sync(game)

                if den > 0:
                    out[i] = num / den + (scores[i] - raw[i])
        except (TimeoutError, SearchTimeout):
            game_sync = getattr(self, "_native_sync", None)
            game_sync(game)

            return None

        return out

    def _adjusted(self, game, moves, depth, scores):

        if self.savethreat and depth <= self.SAVE_MAX_DEPTH:
            scores = self._save_threatened(game, moves, scores)

        if self.fork:
            scores = self._fork_adjust(game, moves, scores)

        if self.cash:
            scores = self._cash_adjust(game, moves, scores)

        if self.mate1:
            scores = self._mate1_adjust(game, moves, scores)

        if self.matenet and len(game.active_players) >= 3:
            scores = self._net_adjust(game, moves, scores)

        if self.book is not None and len(game.history) < BOOK_PLIES:
            me = game.turn

            if self.book2:
                from foursight.book import BOOK2_MOVES, canonical
                mine = [canonical(me, r.move) for r in game.history
                        if r.move.piece.color is me]

                if len(mine) < BOOK2_MOVES:
                    scores = [s + self.book.bonus_own(me, m, mine)
                              for s, m in zip(scores, moves)]
                else:
                    scores = [s + self.book.bonus(me, m)
                              for s, m in zip(scores, moves)]
            else:
                scores = [s + self.book.bonus(me, m)
                          for s, m in zip(scores, moves)]

        if not mating_bonus(game, game.turn, 1.0):
            return scores

        me = game.turn
        adjusted = []

        for move, score in zip(moves, scores):
            game.make_move(move)
            game.next_turn()
            seen = game.rep_counts.get(
                repetition_key(game, compute_hash(game)), 0
            )
            game.undo_move()
            adjusted.append(score - self.REPEAT_PENALTY * seen)

        return adjusted

    def _score_root_all(self, game, moves, depth):
        me = game.turn

        return [
            play_and_search(game, m, max(depth - 1, 0)).players[me].total()
            for m in moves
        ]

    def close(self):
        """Stop the worker processes (parallel players only)."""
        if self.searcher is not None:
            self.searcher.close()
            self.searcher = None

        if self._ng is not None:
            self._ng.close()
            self._ng = None
            self._native_q = None

    def _bookvary_pick(self, match, game, last, previous):
        """bookvary: a book-weighted draw among the moves the search holds
        level, in a quiet opening position; None when it does not apply."""
        from foursight.book import canonical

        me = game.turn
        mine = [canonical(me, r.move) for r in game.history
                if r.move.piece.color is me]

        if len(mine) >= self.BOOKVARY_MOVES:
            return None

        moves, scores, exact = last

        if not self._quiet_position(game, moves):
            return None                 # a check, a piece to take, an attacked piece

        def level(data):
            if data is None:
                return None

            dm, ds, dx = data
            good = [(m, sc) for m, sc, ok in zip(dm, ds, dx or [True] * len(dm))
                    if ok and sc != float("-inf")]

            if not good:
                return None

            top = max(sc for _, sc in good)

            return {id(m) for m, sc in good if sc >= top - self.BOOKVARY_MARGIN}

        now = level(last)
        before = level(previous)
        pool = [m for m in moves if now and id(m) in now
                and (before is None or id(m) in before)]
        weights = [self.bookvary.opening_probability(me, m, mine) for m in pool]
        keep = [i for i, w in enumerate(weights) if w >= self.BOOKVARY_MIN]
        pool = [pool[i] for i in keep]
        weights = [weights[i] for i in keep]

        if not pool or sum(weights) <= 0:
            return None

        return self.vary_rng.choices(pool, weights)[0]

    KEEPMAT_TIE = 0.005

    def _pair_update(self, match):
        """oppmpair: bring the pair-history tracker up to the live game and
        keep its residuals (fixed for this search) in self._pair_h."""
        self._pair_h = None

        if not getattr(self, "oppm_pair", False):
            return

        try:
            from foursight import oppmodel, pairhist

            cfg = (oppmodel.seat_theta() or {}).get("pair")

            if cfg is None:
                return

            if getattr(self, "_pair_tracker", None) is None:
                self._pair_tracker = pairhist.PairHistory(cfg)

            self._pair_h = self._pair_tracker.update(match)
        except Exception:
            self._pair_tracker = None          # never let the model cost a move


    RISK_VALUE = {PieceType.PAWN: 1, PieceType.KNIGHT: 3, PieceType.BISHOP: 5,
                  PieceType.ROOK: 5, PieceType.QUEEN: 9,
                  PieceType.DENOTED_QUEEN: 9}

    def _risk(self, game, move):
        """Strength of my pieces that would be lost for nothing (or at a
        loss) after `move`: pieces attacked with a positive exchange loss."""
        from foursight.blunders import exchange_loss

        me = move.piece.color
        game.make_move(move)

        try:
            risk = 0

            for piece in game.board.pieces_of_color(me):
                if piece.type is PieceType.KING or piece.zombie:
                    continue

                if exchange_loss(game, piece.square, piece, me) > 0:
                    risk += self.RISK_VALUE.get(piece.type, 1)

            return risk
        finally:
            game.undo_move()

    def _keepmat_pick(self, game, last):
        """keepmat: the best of the moves tied with the top score (within
        KEEPMAT_TIE) by (my pieces left en prise, minus the value captured);
        None when there is no tie to break."""
        moves, scores, exact = last
        ok = exact if exact is not None else [True] * len(moves)
        kept = [(m, sc) for m, sc, x in zip(moves, scores, ok)
                if x and sc != float("-inf")]

        if not kept:
            return None

        top = max(sc for _, sc in kept)
        pool = [m for m, sc in kept if sc >= top - self.KEEPMAT_TIE]

        if len(pool) < 2:
            return None

        def gain(m):
            c = m.captured_piece

            return 0 if c is None or c.zombie else self.RISK_VALUE.get(c.type, 1)

        keyed = [(self._risk(game, m), -gain(m), i) for i, m in enumerate(pool)]

        return pool[min(keyed)[2]]

    @staticmethod
    def _quiet_position(game, moves):
        """Nothing to calculate: not in check, no capture of a piece that wins
        material (pawn trades are everywhere in a four-player opening), and
        none of my own pieces other than king and pawns losing material."""
        me = game.turn

        if is_in_check(game.board, me):
            return False

        from foursight.blunders import exchange_loss

        # a capture matters only when it wins something (an even bishop swap
        # is not a reason to think hard), a piece of mine only when it would
        # actually lose material (a defended knight under attack is fine)
        for m in moves:
            c = m.captured_piece

            if (c is not None and not c.zombie and c.type is not PieceType.PAWN
                    and exchange_loss(game, m.to_square, c, c.color) > 0):
                return False

        return not any(
            p.type not in (PieceType.KING, PieceType.PAWN) and not p.zombie
            and exchange_loss(game, p.square, p, me) > 0
            for p in game.board.pieces_of_color(me)
        )

    def _quiet_opening(self, game, moves, ply):
        """fastopen: an early position with nothing to calculate."""
        return bool(self.fastopen and ply < self.FASTOPEN_PLIES
                    and self._quiet_position(game, moves))

    def _pick(self, moves, scores, exact=None):
        """A best move; `exact` (per move) leaves out the cut-off ones."""
        if exact is not None:
            kept = [(m, sc) for m, sc, ok in zip(moves, scores, exact) if ok]
            moves, scores = [m for m, _ in kept], [sc for _, sc in kept]

        best = max(scores)

        return self.rng.choice(
            [m for m, sc in zip(moves, scores) if sc == best]
        )

    def choose(self, match, clock_info):
        if match.worth_claiming(match.turn):
            return Decision("claim_win")

        game = match.game
        self._prepare(match)
        self._pair_update(match)

        if self.mate_seconds:
            budget = self._budget(match, clock_info)
            seconds = (
                self.mate_seconds if budget is None
                else min(self.mate_seconds, budget)
            )
            found = mating_move(game, game.turn, seconds, self.mate_depth,
                                prefer=getattr(self, "mate_target", None),
                                promoting=True)

            if found is not None:
                self.mate_target = mating_move.target
                move, depth, nodes = found
                self.last_search = {
                    "depth": depth, "nodes": nodes, "seconds": seconds,
                    "budget": budget, "mate_search": True,
                }

                return Decision(move)

        self._fork_cache = {}
        moves = sorted(match.legal_moves(), key=move_key)
        if self.tiered:
            order_tiered(game, moves)
        else:
            order_moves(game, moves, thorough=True)

        self._deadline_epoch = time.time() + 1e9
        self._native_q = None

        if self.native and not self.parallel and not self.coopmate:
            self._native_sync(game)

        if self.parallel:
            if self.searcher is None:
                from foursight.parallel_search import ClockedSearcher

                self.searcher = ClockedSearcher(
                    None if self.parallel is True else self.parallel
                )

            self.searcher.prepare(game)

        if not self.timed:
            scores = self._root_scores(game, moves, self.depth)
            exact = self.last_exact

            if self.oppm:
                new = (self._oppm_rescore(game, moves, scores, self.last_raw,
                                          self.depth, 0.0)
                       if exact is None or all(exact) else None)

                if new is None:
                    self.oppm_fallbacks += 1
                else:
                    self.oppm_calls += 1
                    self.oppm_changed += (self._pick(moves, new)
                                          is not self._pick(moves, scores, exact))
                    return Decision(self._pick(moves, new))

            return Decision(self._pick(moves, scores, exact))

        return Decision(self._choose_timed(match, clock_info, moves))

    def _partial_pass(self, game, moves, prev_scores, depth, seconds,
                      base_history, bounds=()):
        """The time left is too short for a whole `depth` search, so look at
        the best moves of the last depth first, one at a time, until the time
        is up: [(move, score)] of those that finished. The first is the move
        about to be played, so a refutation one ply deeper is found; a move
        that was ruled out (-inf) stays ruled out."""
        found = []
        saved = game.deadline
        game.deadline = time.perf_counter() + seconds
        # Moves within a fifth of a place of each other count as level (the
        # last depth often leaves dozens of quiet moves tied); among those a
        # capture goes first, so a sure win a ply deeper is looked at first.
        floor = math.floor
        order = sorted(
            (m for m in moves
             if prev_scores.get(id(m), float("-inf")) != float("-inf")),
            key=lambda m: (1 if id(m) in bounds else 0,
                           -floor(prev_scores[id(m)] / 0.2),
                           0 if m.captured_piece is not None else 1))

        try:
            for move in order:

                score = self._root_scores(game, [move], depth)[0]

                if score != float("-inf"):
                    found.append((move, score))
        except SearchTimeout:
            while len(game.history) > base_history:
                game.undo_move()
        finally:
            game.deadline = saved

        return found

    def _choose_timed(self, match, clock_info, moves):
        game = match.game

        if len(moves) == 1:
            self.last_search = {"depth": 0, "nodes": 0, "seconds": 0.0}

            return moves[0]

        start = self.timer()
        fast_open = False
        no_min = False        # mindN / crit do not apply to this move
        budget = self._budget(match, clock_info)

        if budget is not None and clock_info is not None \
                and clock_info.remaining:
            remaining = clock_info.remaining[match.turn]
            factor = time_factor(game, moves, match.ply, self.think_hard)

            if self.time3 and len(moves) <= 6:
                factor *= 0.7           # few moves to choose from

            if self.crit and factor <= 1.0:
                factor *= self.CRIT_QUIET       # bank time while it is quiet
            limit = min(0.4 * remaining, max(0.0, remaining - 1.0))
            budget = min(budget * factor, limit)
            if self._quiet_opening(game, moves, match.ply):
                fast_open = True
                budget = min(budget, self.FASTOPEN_SECONDS)
            no_min = fast_open

            if (self.reserve and not fast_open and remaining < self.RESERVE_BELOW
                    and self._quiet_position(game, moves)):
                # reserve: a quiet position with the clock getting short is
                # played at whatever depth the budget gives, so the time is
                # there when something happens
                no_min = True

            # time3: a search whose best move is still changing may run
            # over the budget, up to 1.5 times (never past the limit)
            hard = (min(budget * 1.5, limit)
                    if (self.time3 or self.tm2) else budget)
            crit_cap = (min(0.6 * remaining, 3.0 * budget, self.CRIT_MAX,
                            max(0.0, remaining - 1.0))
                        if self.crit and not no_min else None)
        else:
            hard = budget
            crit_cap = None

            if self.tm2 and budget is not None:
                # Fixed time per move: what earlier moves did not use may be
                # spent here, so the average stays at the budget.
                hard = budget + min(self.bank, TM2_BANK_CAP * budget)

            if self.min_depth and budget is not None and not no_min:
                # mindN with no clock: the depths up to N may run to 2.5x the
                # budget (a depth-5 search that needs 7 s on a 5 s move).
                hard = max(hard, 2.5 * budget)

        clocked = clock_info is not None and bool(clock_info.remaining)
        # (on a clock the budget already carries time_factor)
        urgent = bool(self.tm2 and not clocked
                      and time_factor(game, moves, match.ply) > 1.0)

        search_t0 = time.perf_counter()
        game.deadline = (
            None if budget is None else search_t0 + hard
        )

        if budget is not None:
            self._deadline_epoch = time.time() + hard
            epoch_t0 = time.time()

        threat_in = None
        raw_last = None
        vary_in = None
        vary_prev = None
        win_depth = {}                  # fastwin: id(move) -> first depth it scored as a win
        base_history = len(game.history)
        result = moves[0]               # the best-ordered move, if nothing finishes
        reached = 0

        fallback = False

        if self.instant and budget is not None and budget < INSTANT_BELOW:
            fallback = True
            # Little time: a depth-1 search without quiescence (a few ms)
            # is the fallback, instead of the first move in the ordering
            # when even depth 1 with quiescence does not finish.
            saved_depth, saved_deadline = game.q_depth, game.deadline
            game.deadline = None
            game.q_depth = 0

            try:
                first = self._root_scores(game, moves, 1)
                result = self._pick(moves, first, self.last_exact)
            finally:
                game.q_depth, game.deadline = saved_depth, saved_deadline
        last_time, ratio = None, 4.0
        elapsed = 0.0
        prev_scores = {}
        prev_bounds = set()
        partial_done = None
        stable = 0
        unstable = False
        close = clear = False
        stop, predicted = "D", None
        finished = None

        try:
            for depth in range(1, self.max_depth + 1):
                if budget is not None and last_time is not None:
                    allowed = (
                        hard if (self.time3 and unstable)
                        or (self.tm2 and (unstable or urgent or close))
                        else budget
                    )

                    if (crit_cap is not None and unstable
                            and depth <= self.CRIT_DEPTH
                            and crit_cap > allowed
                            and elapsed + last_time * ratio <= crit_cap):
                        # the pick has just changed at a shallow depth: this
                        # is where the extra time goes
                        allowed = crit_cap
                        game.deadline = search_t0 + crit_cap
                        self._deadline_epoch = epoch_t0 + crit_cap
                        self.crit_used = True

                    if (elapsed + last_time * ratio > allowed
                            and not (self.min_depth and not no_min
                                     and depth <= self.min_depth
                                     and elapsed < 0.5 * budget)):
                        stop, predicted = "P", elapsed + last_time * ratio
                        if self.partial and allowed - elapsed > 0.05:
                            found = self._partial_pass(
                                game, moves, prev_scores, depth,
                                allowed - elapsed, base_history, prev_bounds)

                            if found:
                                partial_done = (len(found), len(prev_scores))
                                result = self._pick(
                                    [m for m, _ in found],
                                    [sc for _, sc in found])

                        break

                began = self.timer()
                scores = self._root_scores(game, moves, depth)
                took = self.timer() - began
                prev_scores = {id(m): sc for m, sc in zip(moves, scores)}
                prev_bounds = (set() if self.last_exact is None else
                               {id(m) for m, ok in zip(moves, self.last_exact)
                                if not ok})

                previous = result
                result = self._pick(moves, scores, self.last_exact)
                vary_prev = vary_in
                vary_in = (list(moves), list(scores), self.last_exact)
                reached = depth

                if self.fastwin and self.last_raw is not None:
                    raw_last = (list(moves), list(self.last_raw))
                    for m, rw in zip(moves, self.last_raw):
                        if rw >= self.WIN_RAW and id(m) not in win_depth:
                            win_depth[id(m)] = depth

                if self.threat:
                    threat_in = (list(moves), list(scores), depth, self.last_exact)

                if self.oppm:
                    finished = (list(moves), list(scores),
                                None if self.last_raw is None else list(self.last_raw),
                                depth, self.last_exact)
                stable = stable + 1 if result is previous else 1
                unstable = depth >= 2 and result is not previous

                exact = self.last_exact

                if self.tm2:
                    flags = exact or [True] * len(scores)
                    top = sorted(((x, ok) for x, ok in zip(scores, flags)
                                  if x != float("-inf")),
                                 reverse=True)[:2]
                    gap = top[0][0] - top[1][0] if len(top) == 2 else 9.9
                    clear = gap >= TM2_CLEAR
                    # a cut-off move may be the true runner-up, and all that
                    # is known of it is that it is 0.001 or more below the
                    # best: so no gap is claimed, close or clear
                    if exact is not None and not all(exact):
                        close = clear = False
                    else:
                        close = gap < TM2_CLOSE

                if last_time:
                    ratio = max(took / last_time, 3.0)

                    if self.ratio_cap:
                        # depth 1 is so cheap that depth 2 / depth 1 can be
                        # 30 or more, where one more ply costs 5-10 times
                        ratio = min(ratio, max(self.ratio_cap, 3.0))

                last_time = max(took, 1e-4)
                elapsed = self.timer() - start

                if (self.tm2 and budget is not None and clear and depth >= 2
                        and stable >= 2 and elapsed >= 0.25 * budget):
                    stop = "C"
                    break               # settled: keep the rest for later

                if (
                    budget is not None
                    and stable >= (2 if self.time3 else STABLE_DEPTHS)
                    and elapsed >= (0.4 if self.time3 else STABLE_SHARE) * budget
                ):
                    stop = "S"
                    break

                # Search the best moves first next time round.
                order = sorted(range(len(moves)), key=lambda i: -scores[i])
                moves = [moves[i] for i in order]
        except SearchTimeout:
            stop = "T"
            # Put the board back as it was before the aborted line.
            while len(game.history) > base_history:
                game.undo_move()
        finally:
            game.deadline = None

        if self.fastwin and raw_last is not None:
            fm, fr = raw_last
            wins = [(self._risk(game, m) if self.margin else 0,
                     win_depth.get(id(m), 99), -r, i) for i, (m, r)
                    in enumerate(zip(fm, fr)) if r >= self.WIN_RAW]

            if wins:
                result = fm[min(wins)[3]]
                vary_in = None          # a forced win is never varied

        if self.keepmat and vary_in is not None and stop != "T":
            picked = self._keepmat_pick(game, vary_in)

            if picked is not None:
                result = picked
                vary_in = None

        if self.bookvary is not None and vary_in is not None:
            picked = self._bookvary_pick(match, game, vary_in, vary_prev)

            if picked is not None:
                result = picked
                self.vary_used += 1
                vary_in = None

        if (self.vary and vary_in is not None and match.ply < self.VARY_PLIES
                and stop != "T"):
            vm, vs, vx = vary_in
            kept = [(m, sc) for m, sc, ok in zip(vm, vs, vx or [True] * len(vm))
                    if ok and sc != float("-inf")]

            if kept:
                top = max(sc for _, sc in kept)
                pool = [m for m, sc in kept if sc >= top - self.VARY_MARGIN]

                if len(pool) > 1:
                    result = self.vary_rng.choice(pool)
                    self.vary_used += 1

        if (self.threat and threat_in is not None
                and threat_in[2] >= self.THREAT_MIN_DEPTH
                and len(game.active_players) >= 3):
            # After the search, so the (slow) threat count is not charged
            # against its time budget.
            tm, ts, td, tx = threat_in
            result = self._pick(tm, self._threat_adjust(game, tm, ts), tx)

        if self.oppm and finished is not None:
            fm, fs, fr, fd, fx = finished
            new = None

            if fx is None or all(fx):
                spent = self.timer() - start
                seconds = (max(budget - spent, 0.5 * budget)
                           if budget is not None else 0.0)
                new = self._oppm_rescore(game, fm, fs, fr, fd, seconds)

            if new is None:
                self.oppm_fallbacks += 1
            else:
                self.oppm_calls += 1
                chosen = self._pick(fm, new)
                self.oppm_changed += chosen is not self._pick(fm, fs, fx)
                result = chosen

        self.last_search = {
            "depth": reached,
            "nodes": (self.searcher.nodes if self.searcher is not None
                      else game.search_stats.nodes),
            "seconds": self.timer() - start,
            "budget": budget,
            "fallback": fallback,
            "partial": partial_done,
            "stop": stop,              # D max depth, P predicted too long, S stable, C settled, T timeout
            "predicted": predicted,
        }
        self.depth_hist[reached] = self.depth_hist.get(reached, 0) + 1

        if (self.tm2 and budget is not None
                and not (clock_info is not None and clock_info.remaining)):
            spent = self.timer() - start
            self.bank = max(0.0, min(self.bank + budget - spent,
                                     TM2_BANK_CAP * budget))

        return result


# -------------------------------------------------------------------
# Games
# -------------------------------------------------------------------

def play_game(players, time_control, rules=None, max_plies=600,
              game=None, clock=time.perf_counter, walking_king_random=True,
              stop=None, stop_record=False, points=None, ply=0,
              notation=None):
    """
    Play one game. `players` maps Color -> player. Returns an Outcome.

    A player who runs out of time is flagged, one who returns an illegal
    move is eliminated ("illegal_move"), and a game reaching max_plies
    ends as it stands (reason "max_plies"). time_control=None plays
    without clocks.

    walking_king_random=False: a walking king (see foursight.match) is
    moved by the player of that color, with no clock, instead of at
    random.

    stop: a function of the match; the first time it is true the game ends
    as it stands (reason "decided", for A/B runs: foursight.earlystop).
    stop_record=True only notes the ply (Outcome.early_ply) and plays on.

    points: the match's points at the start, for a `game` taken from the
    middle of another one (a new Match starts every player at 0).
    ply: the ply it starts at (the clock budget and the opening rules go by
    it); max_plies counts from 0 as before, so pass ply + the length wanted.
    """
    match = Match(game, rules or ScoringRules(),
                  walking_king_random=walking_king_random)

    if points:
        match.points.update(points)

    match.ply = ply

    if notation:
        match.notation.extend(notation)     # moves played before `game`

    clocks = Clocks(time_control) if time_control is not None else None
    early_ply = None
    search_log = []
    # for `undo` (a human typed it): the start and every move since
    import copy

    base = (copy.deepcopy(game), dict(points or {}), ply,
            list(notation or []))
    record = []                 # [(from, to)] since the start, plain moves
    record_ok = True            # False once a resign / flag / walking king

    while not match.over:

        if stop is not None and early_ply is None and stop(match):
            early_ply = match.ply

            if not stop_record:
                match.end_game("decided")
                break

        if match.ply >= max_plies:
            match.end_game("max_plies")
            break

        color = match.turn
        info = (
            ClockInfo(dict(clocks.remaining), time_control.increment)
            if clocks else ClockInfo({}, 0.0)
        )

        if color in match.walking:
            # Manual walking king: no clock, and a bad answer just
            # means a random move rather than another elimination.
            decision = players[color].choose(match, info)
            record_ok = False

            try:
                match.play(decision.action)
            except ValueError:
                match.play(match.legal_moves()[0])

            continue

        started = clock()
        player = players[color]
        reporter = getattr(player, "inner", player)    # arena wrapper

        if hasattr(reporter, "last_search"):
            reporter.last_search = None  # so a book move leaves no stale note

        before = info.remaining.get(color) if info.remaining else None
        ply_before = match.ply
        decision = player.choose(match, info)
        elapsed = (
            decision.elapsed if decision.elapsed is not None
            else clock() - started
        )
        note = getattr(reporter, "last_search", None)

        if note:
            search_log.append((ply_before + 1, color, before, elapsed, note))

        if clocks and clocks.charge(color, elapsed):
            record_ok = False
            match.flag(color)
            continue

        action = decision.action

        if isinstance(action, tuple) and action and action[0] == "undo":
            if clocks or not record_ok:
                print("  undo needs --time none and a game without "
                      "resignations")
                continue

            keep = action[1] - base[2]

            if keep < 0 or keep > len(record):
                print("  that is before the point the game was resumed from")
                continue

            match = Match(copy.deepcopy(base[0]), rules or ScoringRules(),
                          walking_king_random=walking_king_random)
            match.points.update(base[1])
            match.ply = base[2]
            match.notation.extend(base[3])

            for start, end in record[:keep]:
                match.play([m for m in match.legal_moves()
                            if m.from_square == start
                            and m.to_square == end][0])

            del record[keep:]
            print(f"  back to ply {match.ply}: "
                  f"{match.turn.name.title()} to move")
            continue

        if action == "resign":
            record_ok = False
            match.resign(color)
        elif action == "claim_win":
            record_ok = False

            if match.can_claim_win(color):
                match.claim_win(color)
            else:
                match.resign(color, "illegal_move")
        else:
            try:
                match.play(action)
                record.append((action.from_square, action.to_square))
            except ValueError:
                record_ok = False
                match.resign(color, "illegal_move")

    return Outcome(match, clocks, players, time_control, early_ply,
                   search_log)


def display_name(player):
    """The name shown for a player: its label (a bot with hidden traits
    shows them, e.g. gambler[vengeful+greedy]) or its name."""
    return getattr(player, "label", None) or getattr(
        player, "name", type(player).__name__
    )


def all_seatings(names):
    """All 24 ways to seat four entrants, in six groups of four rotations
    (so any whole number of groups is balanced across the seats)."""
    from itertools import permutations

    names = list(names)
    seen, groups = set(), []

    for order in permutations(range(len(names))):
        if order in seen:
            continue

        group = []

        for shift in range(len(names)):
            rotated = tuple(order[(i + shift) % len(names)]
                            for i in range(len(names)))
            seen.add(rotated)
            group.append(rotated)

        groups.append(group)

    return [
        {SEATS[i]: names[order[i]] for i in range(len(names))}
        for group in groups for order in group
    ]


def cyclic_seatings(names):
    """Each entrant in each seat once: 4 rotations of the seat order."""
    n = len(names)

    return [
        {SEATS[i]: names[(i + shift) % n] for i in range(n)}
        for shift in range(n)
    ]


def run_series(entrants, seatings, time_control, games_per_seating=1,
               seed=0, rules=None, max_plies=600, on_game=None):
    """
    entrants: name -> factory(seed) -> player. seatings: list of
    {Color: name}. Returns {name: {games, avg_placement, avg_points,
    firsts}}.

    on_game(counter, seating, outcome), if given, is called after each game
    (counter = 1, 2, ... in play order), e.g. to save its PGN.
    """
    totals = {
        name: {"games": 0, "placement": 0.0, "points": 0, "firsts": 0}
        for name in entrants
    }

    counter = 0

    for seating in seatings:
        for _ in range(games_per_seating):
            counter += 1
            players = {
                color: entrants[name](seed * 1000 + counter * 10 + i)
                for i, (color, name) in enumerate(seating.items())
            }

            outcome = play_game(players, time_control, rules, max_plies)
            result = outcome.result

            for player in players.values():
                if hasattr(player, "close"):
                    player.close()

            if on_game is not None:
                on_game(counter, seating, outcome)

            for color, name in seating.items():
                t = totals[name]
                t["games"] += 1
                t["placement"] += result.placements[color]
                t["points"] += result.points[color]
                t["firsts"] += 1 if result.placements[color] == 1.0 else 0

    return {
        name: {
            "games": t["games"],
            "avg_placement": t["placement"] / t["games"] if t["games"] else None,
            "avg_points": t["points"] / t["games"] if t["games"] else None,
            "firsts": t["firsts"],
        }
        for name, t in totals.items()
    }