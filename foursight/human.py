"""
A human player for the arena: it prints the board and asks for a move.

    py tools/play.py --players human,placement:auto,hunter,vulture --time none

At the prompt type a move in game-record notation (h2-h3, Nj1-i3, Bf1xNc4,
O-O, d7-d8=D) - the check marks and the capture letter are optional - or:

    moves     list your legal moves        board    show the board again
    resign    resign                       claim    claim the win (if allowed)
    help      this text                    log      the game so far
    undo      take back the last move      undo 6   take back the last 6 moves
    undo 14r  go back to just after Red's move in line 14 of the list above
              (r, b, y or g: the colour letter); everything after it is
              taken back, for a game that went wrong on the website too
              (needs --time none and a game in which nobody has left yet)

The board is plain text, Red at the bottom: a lower-case colour letter and
a piece letter (rN = red knight, bQ = blue queen, yP = yellow pawn, gK =
green king). A piece of a player who has been eliminated has an x in front
of the colour (xb). Thinking time at the prompt counts on the clock.
"""

import os
import re
import sys

from foursight.arena import Decision
from foursight.pgn import LETTER, format_pgn  # noqa: F401  (LETTER used below)
from foursight.pieces import Color
from foursight.replay import parse_move

COLOR_LETTER = {Color.RED: "r", Color.BLUE: "b", Color.YELLOW: "y",
                Color.GREEN: "g"}
FILES = "abcdefghijklmn"


def piece_text(piece):
    letter = LETTER[piece.type] or "P"
    colour = COLOR_LETTER[piece.color]

    return ("x" if piece.zombie else colour) + letter


def render_board(match):
    """The board as text, rank 14 on top."""
    board = match.game.board
    lines = []

    for rank in range(14, 0, -1):
        cells = []

        for file in FILES:
            name = f"{file}{rank}"

            if not board.square_exists(name):
                cells.append("  ")
                continue

            piece = board.piece_at(name)
            cells.append(piece_text(piece) if piece else " .")

        lines.append(f"{rank:>2} " + " ".join(cells) + f" {rank:<2}")

    lines.append("   " + " ".join(f"{f} " for f in FILES))

    return "\n".join(lines)


def points_line(match):
    return "  ".join(
        f"{c.name.title()} {match.points[c]}"
        + ("" if c in match.game.active_players else " (out)")
        for c in (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)
    )


# Clearing the screen before each turn: the transcript then holds one
# screen (every move so far, then the board) instead of a board per move.
# tools/play.py --no-clear turns it off. Clearing is only done on a real
# terminal; the scrollback is cleared too, so a copy of the whole window at
# the end is just the last screen.
AUTO_CLEAR = True
CLEAR = "\x1b[2J\x1b[3J\x1b[H"
_ANSI = []


def _enable_ansi():
    """Windows consoles need virtual-terminal processing switched on; an
    empty os.system() call does that (and is harmless elsewhere)."""
    if not _ANSI:
        _ANSI.append(True)

        if os.name == "nt":
            os.system("")


def render_log(match, per_line=4):
    """Every move so far, `per_line` to a line ('R' red, 'B' blue, 'Y' yellow,
    'G' green), after a header with the count."""
    notation = list(match.notation)
    lines = [f"Moves so far: {len(notation)}"]

    for i in range(0, len(notation), per_line):
        chunk = notation[i:i + per_line]
        lines.append(f"{i // per_line + 1:>4}. " + "   ".join(
            f"{c.name[0]} {t}" for c, t in chunk))

    return "\n".join(lines)


def recent_moves(match, since):
    """'Blue: Nc6-d4' lines for the notation entries from `since` on."""
    return [f"  {c.name.title()}: {t}" for c, t in match.notation[since:]]


# Moves the bots made, as plain squares for someone who clicks them on a
# website by hand: (colour, text), appended by Announced, shown by
# HumanPlayer on its next turn.
RELAY = []


def relay_text(match, move):
    """'Yellow: knight d12 -> f11 (the other knight could also reach f11:
    use the one on d12)' for a bot's move, made before it is played."""
    me = match.turn
    kind = move.piece.type.name.lower()
    text = f"{me.name.title()}: {kind} {move.from_square} -> {move.to_square}"

    if move.captured_piece is not None:
        taken = move.captured_piece.type.name.lower()
        text += f" (takes the {taken})"

    if getattr(move, "promotion", None) is not None:
        text += " (promotes)"

    others = sorted({
        m.from_square for m in match.legal_moves()
        if m.piece.type is move.piece.type and m.to_square == move.to_square
        and m.from_square != move.from_square
    })

    if others:
        text += (f"  !! a {kind} on {', '.join(others)} can also reach "
                 f"{move.to_square}: click the one on {move.from_square}")

    return text


class Announced:
    """Wraps a bot so that each move it makes is written out as plain squares
    in RELAY (the human screen prints them on the next turn)."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "bot")

    def __getattr__(self, attribute):
        return getattr(self.inner, attribute)

    def choose(self, match, info):
        me = match.turn
        decision = self.inner.choose(match, info)

        if not isinstance(decision.action, str):
            RELAY.append((me, relay_text(match, decision.action)))

        return decision


class HumanPlayer:
    name = "Human"

    def __init__(self, seed=0, read=input, write=print, clear=None):
        self.read = read
        self.write = write
        self.seen = 0               # notation entries already shown
        self.relayed = len(RELAY)   # RELAY entries already shown

        if clear is None:
            clear = AUTO_CLEAR and write is print and sys.stdout.isatty()

        self.clear = clear

    def show(self, match, info):
        if self.clear:
            return self._show_clear(match, info)

        self.seen = min(self.seen, len(match.notation))     # after an undo
        self.write("")
        self.write(render_board(match))
        new = recent_moves(match, self.seen)
        self.seen = len(match.notation)

        if new:
            self.write("since your last move:")
            self.write("\n".join(new))

        self._show_relay()
        self.write(points_line(match))

        if info is not None and info.remaining:
            left = info.remaining[match.turn]
            self.write(f"your clock: {int(left // 60)}:{left % 60:04.1f}")

    def _undo_target(self, match, argument):
        """The number of plies to keep, or the reason it cannot be done.

        The list of moves shows a line per four entries, and a player who has
        left the game still has his place in it ("G #"), so the entries are
        not the plies: the plies are the entries that are moves."""
        if any(text in ("T", "R", "S") for _c, text in match.notation):
            return "undo does not work after a resignation, a flag or a walking king"

        plies = [i for i, (_c, text) in enumerate(match.notation)
                 if not text.startswith("#")]

        if len(plies) != match.ply:
            return "undo cannot follow this game record"

        argument = argument.replace(" ", "")

        if argument == "":
            keep = match.ply - 1
        elif argument.isdigit():
            keep = match.ply - int(argument)
        else:
            found = re.fullmatch(r"(?:to)?(\d+)([rbyg])", argument)

            if found is None:
                return ("undo, undo N (N moves back) or undo 14r (back to "
                        "just after Red's move in line 14)")

            line, letter = int(found.group(1)), found.group(2)
            chunk = match.notation[(line - 1) * 4:line * 4]
            spots = [(line - 1) * 4 + i for i, (c, t) in enumerate(chunk)
                     if COLOR_LETTER[c] == letter and not t.startswith("#")]

            if not spots:
                return f"there is no {letter.upper()} move in line {line}"

            keep = sum(1 for i in plies if i <= spots[0])

        if keep < 0 or keep >= match.ply:
            return "nothing to take back there"

        c, text = (match.notation[plies[keep - 1]] if keep
                   else (None, "the start"))
        answer = self.read(
            f"  go back to just after {c.name.title() + ' ' if c else ''}"
            f"{text} ({match.ply - keep} moves taken back)? [y/N] "
        ).strip().lower()

        if answer not in ("y", "yes"):
            return "not undone"

        return keep

    def _show_relay(self):
        fresh = RELAY[self.relayed:]
        self.relayed = len(RELAY)

        if fresh:
            self.write("bot moves to click on the site:")

            for _color, text in fresh:
                self.write("   " + text)

    def _show_clear(self, match, info):
        """One screen: every move so far, then the board and the standings."""
        _enable_ansi()
        self.seen = min(self.seen, len(match.notation))     # after an undo
        new = recent_moves(match, self.seen)
        self.seen = len(match.notation)
        self.write(CLEAR + render_log(match))
        self.write("")
        self.write(render_board(match))

        if new:
            self.write("since your last move: " + "   ".join(
                line.strip() for line in new))

        self._show_relay()
        self.write(points_line(match))

        if info is not None and info.remaining:
            left = info.remaining[match.turn]
            self.write(f"your clock: {int(left // 60)}:{left % 60:04.1f}")

    def choose(self, match, info):
        me = match.turn
        self.show(match, info)

        while True:
            try:
                text = self.read(f"{me.name.title()} to move > ").strip()
            except EOFError:
                return Decision("resign")
            except KeyboardInterrupt:
                # an accidental Ctrl-C must not end the game (it cost a game once)
                self.write("\n(Ctrl-C ignored: type 'quit' to leave the game)")
                continue

            word = text.lower()

            if word in ("resign", "quit", "exit"):
                return Decision("resign")

            if word in ("claim", "claim win"):
                if match.can_claim_win(me):
                    return Decision("claim_win")

                self.write("you cannot claim a win now")
                continue

            if word == "board":
                self.show(match, info)
                continue

            if word == "moves":
                self.write(", ".join(sorted(
                    _notation(match, m) for m in match.legal_moves()
                )))
                continue

            if word == "log":
                self.write(_log(match))
                continue

            if word in ("help", "?"):
                self.write(__doc__)
                continue

            if word.startswith("undo"):
                keep = self._undo_target(match, word[4:].strip())

                if isinstance(keep, str):
                    self.write("  " + keep)
                    continue

                return Decision(("undo", keep))

            try:
                return Decision(parse_move(match, text))
            except ValueError as error:
                self.write(f"  {error}  (type 'moves' or 'help')")


def _notation(match, move):
    from foursight.pgn import move_text

    return move_text(match.game.board, move, move.captured_piece)


def _log(match):
    return "\n".join(f"{c.name.title()}: {t}" for c, t in match.notation)


# -------------------------------------------------------------------
# Stepping through the bots' moves
# -------------------------------------------------------------------

def wait_for_key(prompt, write=print, read=input):
    """Wait for the space bar (or Enter). Windows reads the key at once;
    elsewhere Enter is needed."""
    try:
        import msvcrt
    except ImportError:
        try:
            read(prompt)
        except EOFError:
            pass                    # input closed: do not wait

        return

    write(prompt, end="", flush=True)

    while True:
        key = msvcrt.getwch()

        if key in (" ", "\r", "\n"):
            break

        if key == "\x03":
            raise KeyboardInterrupt

    write("")


class Paused:
    """
    Wraps a bot so that it moves when you press the space bar. The wait is
    not charged to its clock, only the time it spends thinking.
    """

    def __init__(self, inner, wait=wait_for_key, write=print):
        self.inner = inner
        self.wait = wait
        self.write = write
        self.name = getattr(inner, "name", "bot")

    def __getattr__(self, attribute):
        return getattr(self.inner, attribute)

    def choose(self, match, info):
        import time

        me = match.turn
        self.wait(f"  [{me.name.title()}: press space for its move] ")
        started = time.perf_counter()
        decision = self.inner.choose(match, info)
        took = time.perf_counter() - started

        if not isinstance(decision.action, str):
            self.write(f"  {me.name.title()} plays "
                       f"{_notation(match, decision.action)}")

        return Decision(decision.action, elapsed=took)
