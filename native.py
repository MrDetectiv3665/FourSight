"""
The native (Rust) core, loaded with ctypes. Milestone M0: legal moves and a
perft (legal-move tree) with the same hashes as the Python engine.

    from foursight import native
    if native.available(): ...

The library is built with `cd native && cargo build --release`; it is looked
for in native/lib/ (copy it there on Windows) and native/target/release/.
Nothing in the engine depends on it: without the library every function here
reports "not available" and the Python search runs as before.
"""

import ctypes
import os
import sys

from foursight.pieces import Color, PieceType, PieceState
from foursight.zobrist import PIECE_KEYS, CASTLE_KEYS, EP_KEYS, TURN_KEYS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NSQ = 196
COLORS = list(Color)                       # red, blue, yellow, green
KINDS = list(PieceType)                    # pawn .. king, denoted queen

_lib = None
_lib_path = None
_tried = False
_keep = []


def _names():
    if sys.platform.startswith("win"):
        return ["foursight_native.dll"]
    if sys.platform == "darwin":
        return ["libfoursight_native.dylib"]
    return ["libfoursight_native.so"]


def square_index(name):
    return (int(name[1:]) - 1) * 14 + (ord(name[0]) - ord("a"))


def square_name(index):
    return f"{chr(ord('a') + index % 14)}{index // 14 + 1}"


def load():
    """The library, or None if it is not built."""
    global _lib, _tried

    if _tried:
        return _lib

    _tried = True

    override = os.environ.get("FOURSIGHT_NATIVE_LIB")     # profiling builds

    if override:
        places = [(os.path.dirname(override), [os.path.basename(override)])]
    else:
        places = [(os.path.join(HERE, "native", "lib"), _names()),
                  (os.path.join(HERE, "native", "target", "release"),
                   _names())]

    for folder, names in places:
        for name in names:
            path = os.path.join(folder, name)

            if os.path.exists(path):
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue

                if not hasattr(lib, "fs_score_root"):
                    import warnings

                    warnings.warn(
                        f"{path} is out of date (no search in it): rebuild "
                        "with `cd native; cargo build --release`")
                    continue

                _setup(lib)
                _lib = lib
                global _lib_path
                _lib_path = path

                return _lib

    return None


def available():
    return load() is not None


# spec token -> the library function it needs
_TOKEN_NEEDS = {
    "legalx": "fs_set_legalx", "exactend": "fs_set_exact_end",
    "pawnadv": "fs_set_pawn_weight", "noclaim": "fs_set_claim_only",
}


def missing_for_spec(spec):
    """Tokens of `spec` that the loaded native library cannot do, so that the
    search runs in Python (many times slower) or ignores them. An A/B run
    with a stale library compares a fast search with a slow one."""
    lib = load()
    parts = str(spec).split(":")
    out = []

    for token, func in _TOKEN_NEEDS.items():
        if any(p == token or (token == "pawnadv" and p.startswith(token))
               for p in parts):
            if lib is None or not hasattr(lib, func):
                out.append(token)

    return out


def require_current_library(specs, allow=False):
    """Stop a tool run (SystemExit) when a spec needs a feature that the
    native library lacks; `allow` only prints the warning."""
    problems = {s: missing_for_spec(s) for s in specs}
    problems = {s: m for s, m in problems.items() if m}

    if not problems:
        return

    text = "; ".join(f"{s}: {', '.join(m)}" for s, m in problems.items())
    message = (
        "the native library is older than these specs need (" + text + "). "
        "They would run in the slow Python search or without the feature, "
        "and the comparison would mostly measure speed. Rebuild it: "
        "cd native && cargo build --release")

    if allow:
        print("WARNING: " + message, file=sys.stderr)
    else:
        raise SystemExit("error: " + message + " (--allow-python to run anyway)")


def loaded_path():
    """File of the loaded library (None when it is not loaded)."""
    load()
    return _lib_path


def _array(values):
    arr = (ctypes.c_uint64 * len(values))(*values)
    _keep.append(arr)

    return arr


def _setup(lib):
    piece = [0] * (4 * 7 * NSQ)
    castle = [0] * (4 * NSQ)
    ep = [0] * (4 * NSQ)

    for (color, kind, square), key in PIECE_KEYS.items():
        piece[(COLORS.index(color) * 7 + KINDS.index(kind)) * NSQ
              + square_index(square)] = key

    for (color, square), key in CASTLE_KEYS.items():
        castle[COLORS.index(color) * NSQ + square_index(square)] = key

    for (color, square), key in EP_KEYS.items():
        ep[COLORS.index(color) * NSQ + square_index(square)] = key

    turn = [TURN_KEYS[c] for c in COLORS]

    lib.fs_init.argtypes = [ctypes.c_void_p] * 4
    lib.fs_init.restype = None
    lib.fs_init(_array(piece), _array(castle), _array(ep), _array(turn))

    lib.fs_legal.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.fs_legal.restype = ctypes.c_int32
    lib.fs_perft.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.fs_perft.restype = ctypes.c_uint64


def export(game):
    """(cells, ep, hash, turn, walking) of a Game, for the library."""
    cells = bytearray([255, 0, 0, 0] * NSQ)
    ids = {}

    for piece in game.board.pieces():
        if piece.square is None:
            continue

        i = square_index(piece.square) * 4
        flags = (
            (1 if piece.has_moved else 0)
            | (2 if piece.zombie else 0)
            | (4 if piece.promoted else 0)
            | (8 if piece.state is PieceState.ACTIVE else 0)
        )
        cells[i] = COLORS.index(piece.color)
        cells[i + 1] = KINDS.index(piece.type)
        cells[i + 2] = flags
        cells[i + 3] = len(ids)
        ids[id(piece)] = len(ids)

    ep = (ctypes.c_int16 * 8)(*([-1] * 8))

    for color, (passed, pawn) in game.board.ep_targets.items():
        c = COLORS.index(color)
        ep[c * 2] = square_index(passed)
        ep[c * 2 + 1] = square_index(pawn)

    walking = sum(1 << COLORS.index(c) for c in game.walking)

    export.ids = ids                # id(piece) -> id in the library

    return bytes(cells), ep, game.board.hash, COLORS.index(game.turn), walking


def legal_moves(game, color):
    """Set of (from, to, promotion, castle, en passant) of the legal moves of
    `color`, as the library finds them."""
    lib = load()
    cells, ep, h, turn, walking = export(game)
    out = (ctypes.c_uint32 * 512)()
    n = lib.fs_legal(cells, ep, h, turn, walking, COLORS.index(color), out, 512)

    return {
        (square_name(v & 255), square_name((v >> 8) & 255),
         bool(v >> 16 & 1), bool(v >> 17 & 1), bool(v >> 18 & 1))
        for v in out[:n]
    }, n


def perft(game, depth):
    """(leaf count, wrapping sum of leaf hashes) of the legal-move tree of
    `depth` plies; turns rotate over game.active_players."""
    lib = load()
    cells, ep, h, turn, walking = export(game)
    active = sum(1 << COLORS.index(c) for c in game.active_players)
    checksum = ctypes.c_uint64(0)
    nodes = lib.fs_perft(cells, ep, h, turn, walking, active, depth,
                         ctypes.byref(checksum))

    return nodes, checksum.value


# ---------------------------------------------------------------------
# Milestone M1: a game held by the library (points, mates, walking
# kings, 50-move counter, claims and draws)
# ---------------------------------------------------------------------

NONE = 255


def _setup_game(lib):
    p, i32, u8, u32 = (ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint8,
                       ctypes.c_uint32)
    lib.fs_new.argtypes = []
    lib.fs_new.restype = ctypes.c_void_p
    lib.fs_free.argtypes = [p]
    lib.fs_free.restype = None
    lib.fs_set_config.argtypes = [p, p]
    lib.fs_set_config.restype = None
    lib.fs_set_state.argtypes = [
        p, ctypes.c_char_p, p, ctypes.c_uint64, u8, u8, u8, p, i32, i32,
    ]
    lib.fs_set_state.restype = None
    lib.fs_make.argtypes = [p, u32, u32, u32, u32, u32]
    lib.fs_make.restype = i32
    lib.fs_undo.argtypes = [p]
    lib.fs_undo.restype = None
    lib.fs_next_turn.argtypes = [p]
    lib.fs_next_turn.restype = None
    lib.fs_state.argtypes = [p, p, p]
    lib.fs_state.restype = None
    lib.fs_mated_by_last_move.argtypes = [p, u8]
    lib.fs_mated_by_last_move.restype = i32
    lib.fs_walkers_mated.argtypes = [p, u8]
    lib.fs_walkers_mated.restype = i32
    lib.fs_has_legal.argtypes = [p, u8]
    lib.fs_has_legal.restype = i32
    lib.fs_walking_moves.argtypes = [p, u8, p, ctypes.c_size_t]
    lib.fs_walking_moves.restype = i32
    lib.fs_insufficient.argtypes = [p]
    lib.fs_insufficient.restype = i32
    lib.fs_step_counters.argtypes = [p, p]
    lib.fs_step_counters.restype = i32
    lib.fs_set_params.argtypes = [p, p]
    lib.fs_set_params.restype = None
    lib.fs_eval.argtypes = [p, i32, i32, i32, p, p]
    lib.fs_eval.restype = None
    lib.fs_tactics.argtypes = [p, i32, i32]
    lib.fs_tactics.restype = i32
    lib.fs_set_escaped.argtypes = [p, ctypes.c_uint64]
    lib.fs_set_escaped.restype = None
    lib.fs_order_tiered.argtypes = [p, p, p, ctypes.c_size_t]
    lib.fs_order_tiered.restype = i32
    lib.fs_quick_captures.argtypes = [p, u8, ctypes.c_size_t, p, ctypes.c_size_t]
    lib.fs_quick_captures.restype = i32
    if hasattr(lib, "fs_set_pawn_weight"):
        lib.fs_set_pawn_weight.argtypes = [p, ctypes.c_double]
        lib.fs_set_pawn_weight.restype = None
    if hasattr(lib, "fs_set_exact_end"):
        lib.fs_set_exact_end.argtypes = [p, i32]
        lib.fs_set_exact_end.restype = None
    if hasattr(lib, "fs_set_claim_only"):
        lib.fs_set_claim_only.argtypes = [p, i32]
        lib.fs_set_claim_only.restype = None
    lib.fs_set_search.argtypes = [p, p, ctypes.c_double]
    lib.fs_set_search.restype = None
    if hasattr(lib, "fs_set_ttmove"):
        lib.fs_set_ttmove.argtypes = [p, i32]
        lib.fs_set_ttmove.restype = None
    if hasattr(lib, "fs_set_legalx"):
        lib.fs_set_legalx.argtypes = [p, i32]
        lib.fs_set_legalx.restype = None
    if hasattr(lib, "fs_set_rootprune"):
        lib.fs_set_rootprune.argtypes = [p, i32]
        lib.fs_set_rootprune.restype = None
        lib.fs_root_exact.argtypes = [p, p, ctypes.c_size_t]
        lib.fs_root_exact.restype = ctypes.c_size_t
    if hasattr(lib, "fs_set_schedule"):
        lib.fs_set_schedule.argtypes = [p, ctypes.c_size_t, p]
        lib.fs_set_schedule.restype = None
    lib.fs_set_rep.argtypes = [p, ctypes.c_size_t, p, p, p]
    lib.fs_set_rep.restype = None
    lib.fs_reset_search.argtypes = [p, i32]
    lib.fs_reset_search.restype = None
    lib.fs_score_root.argtypes = [p, ctypes.c_size_t, p, i32,
                                  ctypes.c_double, p, p]
    lib.fs_score_root.restype = i32
    if hasattr(lib, "fs_reply_values"):
        lib.fs_reply_values.argtypes = [p, p, ctypes.c_size_t, p, i32,
                                        ctypes.c_size_t, ctypes.c_double, p, p]
        lib.fs_reply_values.restype = i32
    lib.fs_quiesce.argtypes = [p, i32, ctypes.c_uint32, p, p]
    lib.fs_quiesce.restype = i32
    lib.fs_dump.argtypes = [p, p]
    lib.fs_dump.restype = None
    lib.fs_dump_ep.argtypes = [p, p]
    lib.fs_dump_ep.restype = None
    lib.fs_set_counters.argtypes = [p, i32, i32]
    lib.fs_set_counters.restype = None
    lib.fs_terminal.argtypes = [p, i32, p]
    lib.fs_terminal.restype = i32


def _config(game):
    cp = game.capture_points
    chk = game.check_points

    return [
        game.rep_limit, game.no_progress_limit, game.claim_lead,
        game.live_king_points, game.draw_points,
        game.walking_stalemate_pool, int(game.walking_kings_move),
        int(game.insufficient_draw), int(game.rules_in_search),
        chk[2][0], chk[2][1], chk[3][0], chk[3][1],
    ] + [cp[k] for k in KINDS]


def _default_params():
    from foursight.placement import PlacementParams

    return PlacementParams()


def _mask(colors):
    return sum(1 << COLORS.index(c) for c in colors)


class NativeGame:
    """A copy of a Python Game held by the library."""

    def __init__(self, game=None):
        self.lib = load()

        if not hasattr(self.lib, "_game_ready"):
            _setup_game(self.lib)
            self.lib._game_ready = True

        self.h = ctypes.c_void_p(self.lib.fs_new())

        if game is not None:
            self.sync(game)

    def close(self):
        """Free the library's game (and its table) now. Without it the memory
        goes back only when the garbage collector gets to this object, which
        under PyPy can be long after (the collector does not see the
        library's memory)."""
        h, self.h = getattr(self, "h", None), None

        if h is not None:
            try:
                self.lib.fs_free(h)
            except Exception:
                pass

    def __del__(self):
        self.close()

    def sync(self, game):
        lib = self.lib
        cfg = (ctypes.c_int32 * 20)(*_config(game))
        lib.fs_set_config(self.h, cfg)
        if hasattr(lib, "fs_set_claim_only"):
            # (the position handed over is the root: its mover is the player
            # the search is for, whether or not game.root_color is set yet)
            lib.fs_set_claim_only(
                self.h,
                COLORS.index(game.turn) if getattr(game, "no_claim", False)
                else -1)
        prm = game.eval_params
        prm = prm if prm is not None else _default_params()
        sum_mode = 1 if (sys.implementation.name == "cpython"
                         and sys.version_info >= (3, 12)) else 0
        vals = (ctypes.c_double * 8)(
            prm.temperature, prm.material_weight, prm.development_weight,
            prm.check_penalty, prm.mating_weight, prm.checkmate_points,
            prm.stalemate_points, sum_mode)
        lib.fs_set_params(self.h, vals)
        if hasattr(lib, "fs_set_exact_end"):
            lib.fs_set_exact_end(self.h, int(bool(prm.exact_end)))
        if hasattr(lib, "fs_set_pawn_weight"):
            lib.fs_set_pawn_weight(self.h, float(prm.pawn_weight))
        cells, ep, h, turn, walking = export(game)
        points = (ctypes.c_int32 * 4)(*[game.points[c] for c in COLORS])
        anchor = -1 if game.anchor is None else COLORS.index(game.anchor)
        lib.fs_set_state(self.h, cells, ep, h, turn, walking,
                         _mask(game.active_players), points, anchor,
                         game.anchor_count)
        self.ids = dict(export.ids)

        ints = (ctypes.c_int32 * 7)(
            game.beam or 0, game.q_depth, game.q_breadth,
            int(game.prune_blunders), int(game.escape_threats),
            int(game.q_evade), int(game.cut_enabled))
        lib.fs_set_search(self.h, ints, game.repeat_penalty)
        if hasattr(lib, "fs_set_ttmove"):
            lib.fs_set_ttmove(self.h, int(bool(getattr(game, "tt_move", False))))
        if hasattr(lib, "fs_set_legalx"):
            lib.fs_set_legalx(self.h, int(bool(getattr(game, "legal_exchange", False))))
        if hasattr(lib, "fs_set_schedule"):
            sched = tuple(game.beam_schedule or ())
            arr = (ctypes.c_int32 * max(len(sched), 1))(*sched)
            lib.fs_set_schedule(self.h, len(sched), arr)
        n = len(game.rep_counts)
        hashes = (ctypes.c_uint64 * max(n, 1))()
        masks = (ctypes.c_uint8 * max(2 * n, 1))()
        counts = (ctypes.c_uint32 * max(n, 1))()

        for i, ((hv, active, walking), count) in enumerate(
                game.rep_counts.items()):
            hashes[i], counts[i] = hv, count
            masks[2 * i], masks[2 * i + 1] = _mask(active), _mask(walking)

        lib.fs_set_rep(self.h, n, hashes, masks, counts)
        lib.fs_reset_search(self.h, 1)

    @staticmethod
    def pack(move):
        captured = move.captured_piece
        cap = NONE if captured is None else square_index(captured.square)
        flags = ((1 if move.promotion is not None else 0)
                 | (2 if move.is_castle else 0)
                 | (4 if move.is_en_passant else 0))
        rook = 0

        if move.is_castle:
            rook = (square_index(move.rook.square)
                    | square_index(move.rook_to) << 8)

        return (square_index(move.from_square), square_index(move.to_square),
                cap, flags, rook)

    def make(self, move):
        return self.lib.fs_make(self.h, *self.pack(move))

    def undo(self):
        self.lib.fs_undo(self.h)

    def next_turn(self):
        self.lib.fs_next_turn(self.h)

    def state(self):
        """(hash, turn, points by colour, anchor, anchor_count, history)"""
        out = (ctypes.c_int32 * 8)()
        hv = ctypes.c_uint64(0)
        self.lib.fs_state(self.h, ctypes.byref(hv), out)

        return (hv.value, out[0], tuple(out[1:5]), out[5], out[6], out[7])

    def mated_by_last_move(self, mover):
        m = self.lib.fs_mated_by_last_move(self.h, COLORS.index(mover))

        return {c for c in COLORS if m >> COLORS.index(c) & 1}

    def walkers_mated(self, mover):
        m = self.lib.fs_walkers_mated(self.h, COLORS.index(mover))

        return {c for c in COLORS if m >> COLORS.index(c) & 1}

    def has_legal(self, color):
        return bool(self.lib.fs_has_legal(self.h, COLORS.index(color)))

    def walking_moves(self, color):
        out = (ctypes.c_uint32 * 16)()
        n = self.lib.fs_walking_moves(self.h, COLORS.index(color), out, 16)

        return [(square_name(v & 255), square_name(v >> 8 & 255))
                for v in out[:n]]

    def insufficient(self):
        return bool(self.lib.fs_insufficient(self.h))

    def step_counters(self):
        out = (ctypes.c_int32 * 2)()
        stuck = bool(self.lib.fs_step_counters(self.h, out))

        return out[0], out[1], stuck

    def evaluate(self, what, a=0, b=0, extra=(0, 0, 0, 0)):
        """(utilities, places) by colour of the library's evaluation:
        what = leaf, stand, mate(a = mover, b = mated mask), dead_end,
        draw, placement(extra, a = out mask)."""
        kinds = ("leaf", "stand", "mate", "dead_end", "draw", "placement")
        out = (ctypes.c_double * 8)()
        ex = (ctypes.c_int32 * 4)(*extra)
        self.lib.fs_eval(self.h, kinds.index(what), a, b, ex, out)

        return list(out[:4]), list(out[4:])

    def exchange_loss(self, square):
        return self.lib.fs_tactics(self.h, 0, square_index(square))

    def is_obvious_blunder(self):
        return bool(self.lib.fs_tactics(self.h, 1, 0))

    def leaves_piece_hanging(self):
        return bool(self.lib.fs_tactics(self.h, 2, 0))

    def most_threatened(self, color, escaped_ids=0):
        self.lib.fs_set_escaped(self.h, escaped_ids)
        v = self.lib.fs_tactics(self.h, 3, COLORS.index(color))

        return None if v < 0 else square_name(v)

    @staticmethod
    def _unpack(v):
        return (square_name(v & 255), square_name(v >> 8 & 255),
                bool(v >> 16 & 1), bool(v >> 17 & 1), bool(v >> 18 & 1))

    def order_tiered(self):
        """The legal moves of the player to move, best first, with their
        ordering scores: [(from, to, promo, castle, ep)], [score]."""
        out = (ctypes.c_uint32 * 512)()
        sc = (ctypes.c_double * 512)()
        n = self.lib.fs_order_tiered(self.h, out, sc, 512)

        return [self._unpack(v) for v in out[:n]], list(sc[:n])

    def quick_captures(self, color, breadth=3, escaped_ids=0):
        self.lib.fs_set_escaped(self.h, escaped_ids)
        out = (ctypes.c_uint32 * 64)()
        n = self.lib.fs_quick_captures(self.h, COLORS.index(color), breadth,
                                       out, 64)

        return [self._unpack(v) for v in out[:n]]

    def has_root_prune(self):
        return hasattr(self.lib, "fs_set_rootprune")

    def score_root(self, moves, depth, seconds=0.0, bounds=False):
        """Scores (for the player to move) of the root `moves`, searched
        `depth` plies, and the search counters; None on a timeout. The
        table and the counters go on from the last call (see reset).

        bounds=True allows two-player root pruning (when the library has it
        and the position is two-player): some moves may then be cut off, and
        `self.last_exact` says which scores are exact. A cut-off move's number
        is not its score: only that its exact score is below the best exact
        one. Otherwise every score is exact and `last_exact` is None."""
        n = len(moves)
        use = bool(bounds) and self.has_root_prune()

        if self.has_root_prune():
            self.lib.fs_set_rootprune(self.h, int(use))

        self.last_exact = None
        packed = (ctypes.c_uint32 * (5 * n))()

        for i, m in enumerate(moves):
            packed[5 * i:5 * i + 5] = self.pack(m)

        scores = (ctypes.c_double * n)()
        stats = (ctypes.c_int64 * 6)()
        status = self.lib.fs_score_root(self.h, n, packed, depth, seconds,
                                        scores, stats)

        if status:
            return None, dict(zip(STAT_NAMES, stats))

        if use:
            flags = (ctypes.c_uint8 * n)()

            if self.lib.fs_root_exact(self.h, flags, n) == n:
                self.last_exact = [bool(f) for f in flags]

        return list(scores), dict(zip(STAT_NAMES, stats))

    def has_reply_values(self):
        return hasattr(self.lib, "fs_reply_values")

    def reply_values(self, move, replies, depth, deep_n=None, seconds=0.0):
        """After the root `move`, the opponent's `replies` (Move objects of the
        position after it): [(value vector by colour, shallow score of the
        replier)] with `depth` more plies below each reply, as the search sees
        them (only the first `deep_n` replies get the deep value, the rest
        are NaN there; the shallow score is always given). None when the position after `move` is not an ordinary node
        (the normal score stands); raises TimeoutError when out of time."""
        n = len(replies)
        # a packed move (NativeGame.pack, taken BEFORE the move is made in the
        # Python game: a captured piece has no square afterwards) or a Move
        mv = (ctypes.c_uint32 * 5)(*(move if isinstance(move, tuple) else self.pack(move)))
        packed = (ctypes.c_uint32 * (5 * max(n, 1)))()

        for i, m in enumerate(replies):
            packed[5 * i:5 * i + 5] = self.pack(m)

        vals = (ctypes.c_double * (4 * max(n, 1)))()
        shallow = (ctypes.c_double * max(n, 1))()
        status = self.lib.fs_reply_values(self.h, mv, n, packed, depth,
                                          n if deep_n is None else deep_n,
                                          seconds, vals, shallow)

        if status == 1:
            raise TimeoutError("reply values")

        if status == 2:
            return None

        return [([vals[4 * i + c] for c in range(4)], shallow[i])
                for i in range(n)]

    def quiesce(self, plies, passes=0):
        stats = (ctypes.c_int64 * 6)()
        out = (ctypes.c_double * 4)()
        self.lib.fs_quiesce(self.h, plies, passes, stats, out)

        return list(out), dict(zip(STAT_NAMES, stats))

    def reset(self, clear_table=True):
        self.lib.fs_reset_search(self.h, int(clear_table))

    def dump(self):
        """(cells, ep) of the library's board, as export() gives them."""
        cells = ctypes.create_string_buffer(NSQ * 4)
        ep = (ctypes.c_int16 * 8)()
        self.lib.fs_dump(self.h, cells)
        self.lib.fs_dump_ep(self.h, ep)

        return bytes(cells.raw), list(ep)

    def set_counters(self, anchor, count):
        self.lib.fs_set_counters(self.h, anchor, count)

    def terminal(self, kind):
        """kind 'claim' or 'draw': (totals, places) by colour, or None."""
        out = (ctypes.c_double * 8)()
        ok = self.lib.fs_terminal(self.h, 0 if kind == "claim" else 1, out)

        if not ok:
            return None

        return list(out[:4]), list(out[4:])


STAT_NAMES = ("nodes", "evaluations", "tt_hits", "tt_stores", "pruned",
              "max_depth")


def _has_schedule():
    """The library knows beam schedules (an older build does not)."""
    lib = load()
    return lib is not None and hasattr(lib, "fs_set_schedule")


def _has_pawn_weight():
    """The library knows `pawnadv` (an older build does not)."""
    lib = load()
    return lib is not None and hasattr(lib, "fs_set_pawn_weight")


def _has_exact_end():
    """The library knows `exactend` (an older build does not)."""
    lib = load()
    return lib is not None and hasattr(lib, "fs_set_exact_end")


def _has_claim_only():
    """The library knows `noclaim` (an older build does not)."""
    lib = load()
    return lib is not None and hasattr(lib, "fs_set_claim_only")


def unsupported(game):
    """Why the library cannot search this game as the Python search would
    (None when it can): it implements the default `placement:auto`."""
    from foursight.placement import PlacementParams

    prm = game.eval_params or PlacementParams()
    wanted = (
        (game.evaluator == "placement", "evaluator"),
        (game.rules_in_search, "rules_in_search"),
        (game.tiered_ordering, "tiered_ordering"),
        (not game.cheap_order, "cheap_order"),
        (game.quick_q_order and game.q_filter, "quick_q / qsee"),
        (not game.chk_ext, "chkext"),
        (not game.coop, "coop"),
        (not game.beam_schedule or _has_schedule(), "beam schedule"),
        (game.claim_always, "claim_always"),
        (not getattr(game, "no_claim", False) or _has_claim_only(), "noclaim"),
        (game.cut_enabled in (True, False), "cut"),
        (not (prm.hanging_weight or prm.king_cover_weight
              or prm.king_pressure_weight)
         and (not prm.exact_end or _has_exact_end())
         and (not prm.pawn_weight or _has_pawn_weight()), "evaluation"),
        (game.prune_min_loss == 2, "prune_min_loss"),
    )

    for ok, why in wanted:
        if not ok:
            return why

    return None
