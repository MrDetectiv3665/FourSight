"""Play against a different engine: Tetrarch (github.com/IchNukeDichWeg/Tetrarch,
MIT) over its UCI-like protocol (docs/PROTOCOL.md there).

Spec token `tetrarch` (also `tetrarch:mt500`, a fixed 500 ms per move, or
`tetrarch:nodes20000`; with neither it is given the seat's clock). Set

    TETRARCH_DIR     the unpacked Tetrarch folder (after `./setup.sh` or `make`)
    TETRARCH_PYTHON  the python that has numpy (default `python3`)

The engine is a subprocess; its moves are from-to tokens (`h2h4`, `b7c8q`). A
second board of ITS OWN rules (the tetrarch package, imported from
TETRARCH_DIR) follows the game so that a token can be matched, and so that a
disagreement about the rules shows up here instead of vanishing: when that
board cannot take a move of our game, or the engine answers with a move that
is not legal in ours, `rule_notes` records it and the player plays a random
legal move instead (the first such note is also printed).

Not modelled by Tetrarch: walking kings (a flagged or resigned seat); the
move list it is sent cannot carry them. After the first walking-king move in
our game the player falls back to random legal moves, and says so.
"""

import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time

from foursight.castling import CASTLING
from foursight.match import TURN_ORDER, move_key
from foursight.pieces import PieceType

_STARTS = {"classic": "classic", "modern": "modern"}


def _tetrarch_modules():
    root = os.environ.get("TETRARCH_DIR", "")

    if not root or not os.path.isdir(root):
        raise RuntimeError("set TETRARCH_DIR to the unpacked Tetrarch folder")

    if root not in sys.path:
        sys.path.insert(0, root)

    from tetrarch import board as tb, game as tg, movegen as tm

    return tb, tg, tm


_SHAPE = {PieceType.PAWN: 0, PieceType.KNIGHT: 1, PieceType.BISHOP: 2,
          PieceType.ROOK: 3, PieceType.QUEEN: 4, PieceType.DENOTED_QUEEN: 4,
          PieceType.KING: 5}


def tetrarch_board_from_match(tb, match):
    """A Tetrarch Board (FFA) holding our game's current position.

    Used to put Tetrarch back in step with us when the two rule sets part
    (a seat we have already checkmated, which Tetrarch only removes at its
    own turn). Pieces of seats that are out are dead on both sides; castling
    rights and en passant squares are read off our board; the halfmove clock
    is not carried over. A promoted queen is a plain queen for Tetrarch
    (FEN4 cannot say otherwise).
    """
    game = match.game
    board = game.board
    b = tb.Board(tb.MODE_FFA)
    active = set(game.active_players)

    for p in board.pieces():
        b.sq[tb.sq_from_name(p.square)] = tb.make_piece(
            TURN_ORDER.index(p.color), _SHAPE[p.type])

    b.turn = TURN_ORDER.index(match.turn)
    b.alive = [c in active for c in TURN_ORDER]
    b.points = [int(match.points.get(c, 0)) for c in TURN_ORDER]

    for i, color in enumerate(TURN_ORDER):
        king = next((x for x in board.pieces_of_color(color)
                     if x.type is PieceType.KING), None)

        if king is None or king.has_moved or king.zombie:
            continue

        rights = []

        for king_home, rook_home, _kt, _rt, _name in CASTLING[color]:
            rook = board.piece_at(rook_home)
            rights.append(king.square == king_home and rook is not None
                          and rook.color is color
                          and rook.type is PieceType.ROOK
                          and not rook.has_moved and not rook.zombie)

        b.ck[i], b.cq[i] = rights[0], rights[1]

    for color, (passed, pawn) in board.ep_targets.items():
        b.ep[TURN_ORDER.index(color)] = (tb.sq_from_name(passed),
                                         tb.sq_from_name(pawn))

    b.find_kings()
    b.recompute_key()

    return b


class TetrarchPlayer:
    name = "Tetrarch"

    def __init__(self, seed=0, arg="", setup="modern"):
        self.rng = random.Random(seed)
        self.setup = setup
        self.limit = None
        self.rule_notes = []
        self.proc = None
        self.board = None
        self.tokens = []
        self.seen = 0
        self.broken = False
        self.calls = 0
        self.base = None            # FEN4 token the move list starts from (None: startpos)
        self.resyncs = 0

        for part in (arg or "").split(":"):
            if part.startswith("mt") and part[2:].isdigit():
                self.limit = "go movetime %d" % int(part[2:])
            elif part.startswith("nodes") and part[5:].isdigit():
                self.limit = "go nodes %d" % int(part[5:])

        self.label = "Tetrarch" + (f"({arg})" if arg else "")

    # ---- plumbing -------------------------------------------------------

    def _start(self):
        tb, tg, tm = _tetrarch_modules()
        self._tb, self._tg, self._tm = tb, tg, tm
        self.board = tb.start_board(self.setup, tb.MODE_FFA)
        root = os.environ["TETRARCH_DIR"]
        python = os.environ.get("TETRARCH_PYTHON", "python3")
        self.errlog = os.path.join(tempfile.gettempdir(), "tetrarch_stderr.log")
        err = open(self.errlog, "w")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen([python, "-u", "uci.py"], cwd=root, text=True, bufsize=1,
                                     encoding="utf-8", env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=err)
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        self._send("uci")
        self._wait("uciok", 90)
        self._send("setoption name Setup value " + self.setup)
        self._send("setoption name Mode value ffa")
        self._send("isready")
        self._wait("readyok", 90)

    def _send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _pump(self, proc):
        for line in proc.stdout:
            self.lines.put(line)

        self.lines.put(None)

    def _stderr_tail(self):
        try:
            return open(self.errlog).read()[-600:]
        except OSError:
            return ""

    def _wait(self, token, seconds=120):
        """The next line that starts with `token`; raises, with the engine's
        stderr, when the engine dies or says nothing for `seconds`."""
        end = time.time() + seconds

        while True:
            try:
                line = self.lines.get(timeout=max(end - time.time(), 0.01))
            except queue.Empty:
                raise RuntimeError(f"Tetrarch silent for {seconds}s waiting for {token!r}; "
                                   f"stderr: {self._stderr_tail()!r}")

            if line is None:
                raise RuntimeError(f"Tetrarch exited; stderr: {self._stderr_tail()!r}")

            if line.strip().startswith(token):
                return line.strip()

    def close(self):
        proc, self.proc = self.proc, None

        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    def _note(self, text):
        if not self.rule_notes:
            print("Tetrarch adapter:", text, flush=True)

        self.rule_notes.append(text)

    # ---- following the game --------------------------------------------

    def _follow(self, match):
        """Bring the Tetrarch board up to our game's history."""
        history = match.game.history

        while self.seen < len(history) and not self.broken:
            key = move_key(history[self.seen].move)
            ours = key[0] + key[1]
            found = [m for m in self._tm.gen_legal(self.board)
                     if self._tb.move_str(m).rstrip("abcdefghijklmnpqrt") == ours]

            if not found:
                self._note(f"ply {self.seen}: {ours} is legal in our game, not in Tetrarch's: "
                           "putting Tetrarch back on our position")

                if not self._resync(match):
                    self.broken = True

                return

            self.board.make(found[0])
            self._tg.resolve(self.board)
            self.tokens.append(self._tb.move_str(found[0]))
            self.seen += 1

    def _in_step(self, match):
        """Does Tetrarch's board agree with ours on who moves and who is in?"""
        return (self.board.turn == TURN_ORDER.index(match.turn)
                and self.board.alive == [c in match.game.active_players for c in TURN_ORDER])

    def _resync(self, match):
        """Start Tetrarch's game again from our current position (FEN4).

        Returns False when that cannot be done (then the caller plays random
        moves from here)."""
        self.resyncs += 1

        try:
            board = tetrarch_board_from_match(self._tb, match)
            self._tg.resolve(board)
            fen = "".join(board.to_fen4().split())
        except Exception as e:                       # pragma: no cover - reported, not hidden
            self._note(f"could not rebuild Tetrarch's position: {e!r}")

            return False

        self.board = board
        self.base = fen
        self.tokens = []
        self.seen = len(match.game.history)

        return True

    # ---- the player ----------------------------------------------------

    def _go(self, match, clock_info):
        if self.limit:
            return self.limit

        if clock_info is None:
            return "go movetime 1000"

        seat = {"RED": "r", "BLUE": "b", "YELLOW": "y", "GREEN": "g"}
        parts = ["go"]

        for color, left in clock_info.remaining.items():
            parts.append("%stime %d" % (seat[color.name], max(int(left * 1000), 1)))

        inc = int(clock_info.increment * 1000)

        for letter in "rbyg":
            parts.append("%sinc %d" % (letter, inc))

        return " ".join(parts)

    def _limit_seconds(self):
        """Longest a move may take when the spec fixes it (else None)."""
        if self.limit and self.limit.startswith("go movetime"):
            return int(self.limit.split()[-1]) / 1000.0

        return None

    def _random(self, match):
        from foursight.arena import Decision

        return Decision(self.rng.choice(sorted(match.legal_moves(), key=move_key)))

    def _ask(self, match, clock_info, legal):
        position = ("position fen4 " + self.base) if self.base else "position startpos %s" % self.setup

        if self.tokens:
            position += " moves " + " ".join(self.tokens)

        self._send(position)
        self._send(self._go(match, clock_info))
        line = self._wait("bestmove", 120 + (self._limit_seconds() or 60)).split()
        self.calls += 1
        token = line[1] if len(line) > 1 else ""

        return legal.get(token.rstrip("abcdefghijklmnpqrt"))

    def choose(self, match, clock_info):
        from foursight.arena import Decision

        if self.proc is None:
            self._start()

        self._follow(match)

        if not self.broken and not match.walking and not self._in_step(match):
            self._note(f"ply {len(match.game.history)}: Tetrarch has a different player to move or "
                       "a different set of players in: putting it back on our position")

            if not self._resync(match):
                self.broken = True

        if self.broken or match.walking:
            if match.walking and not self.broken:
                self.broken = True
                self._note("a walking king is in the game: playing random moves from here")

            return self._random(match)

        legal = {}

        for m in match.legal_moves():
            k = move_key(m)
            legal.setdefault(k[0] + k[1], m)

        move = None

        for attempt in range(2):
            move = self._ask(match, clock_info, legal)

            if move is not None or attempt == 1:
                break

            self._note(f"ply {len(match.game.history)}: Tetrarch's answer is not legal in our game: "
                       "putting it back on our position and asking again")

            if not self._resync(match):
                break

        if move is None:
            return self._random(match)

        return Decision(move)
