"""
A game of four-player chess with points, elimination and game end.

Match wraps a Game (the board and the search-friendly make/undo moves)
and adds the rules of play that the search does not model:

    - points for captures, checkmate, stalemate, simultaneous checks,
      draws and last-player-standing
    - eliminating players. A player who is checkmated or stalemated is
      out. A player who resigns or runs out of time is "inactive": their
      pieces become DEAD (they block, can be captured for 0 points, never
      move or attack) but their KING keeps taking turns and walks about at
      random ("dead king walking") until it is checkmated or stalemated.
    - ending the game, final points and placements
    - a record of the game in the notation of foursight.pgn

    match = Match()                       # standard start position
    match.legal_moves()                   # moves for the player to move
    match.play(move)
    match.resign(Color.BLUE)              # also used for running out of time
    match.claim_win(Color.RED)            # when allowed
    match.result                          # None until the game is over

The search (search.py) ignores all of this: inside the search tree no
points are scored, no player is ever eliminated and walking kings do not
move. game.active_players holds only the ACTIVE players; Match keeps the
walking kings separately and moves them itself.

Rules numbers and switches are in scoring.ScoringRules.
"""

import math
import random
from dataclasses import dataclass

from foursight.game import Game
from foursight.move import Move
from foursight.pgn import move_text
from foursight.pieces import Color, PieceType
from foursight.rules import (
    adjacent_squares,
    generate_all_legal_moves,
    is_in_check,
    _attacked_by_any_other_color, is_square_attacked,
)
from foursight.draws import insufficient_material
from foursight.treerules import walking_king_moves
from foursight.scoring import ScoringRules
from foursight.zobrist import compute_hash, xor_turn

TURN_ORDER = (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)

QUEENS = (PieceType.QUEEN, PieceType.DENOTED_QUEEN)

# Leaving for one of these reasons keeps the king on the board, walking.
# (An illegal move is treated like a resignation.)
WALKING_REASONS = ("resign", "flag", "illegal_move")


def move_key(move):
    return (move.from_square, move.to_square, move.promotion)


@dataclass
class Event:
    ply: int
    kind: str
    player: Color | None
    points: int = 0
    detail: str = ""
    victim: Color | None = None     # whose piece was taken (captures)


@dataclass
class GameResult:
    points: dict            # Color -> final points
    placements: dict        # Color -> place (1.0 = first; ties averaged)
    ranking: list           # [[colors tied for 1st], [for next], ...]
    reason: str             # why the game ended
    plies: int


def compute_placements(points):
    """
    Rank players by points, highest first. Players on equal points share
    the average of the places they occupy (two tied for first both get
    1.5).
    """
    order = sorted(points, key=lambda c: -points[c])

    placements = {}
    ranking = []
    i = 0

    while i < len(order):
        j = i

        while j < len(order) and points[order[j]] == points[order[i]]:
            j += 1

        group = order[i:j]
        average_place = (i + 1 + j) / 2

        for color in group:
            placements[color] = average_place

        ranking.append(group)
        i = j

    return placements, ranking


class Match:

    def __init__(self, game=None, rules=None, seed=0,
                 walking_king_random=True):
        """
        walking_king_random=True: a walking king (the king of a player
        who resigned or ran out of time) makes a random legal move on its
        turn. False: the caller moves it with play(), exactly like any
        other player (for analysis, to put the king where it is wanted).
        """
        self.walking_king_random = walking_king_random
        self.rules = rules or ScoringRules()

        if game is None:
            game = Game()
            game.board.load_starting_position()
            game.board.hash = compute_hash(game)

        self.game = game
        game.capture_points = dict(self.rules.capture_points)
        self.points = {color: 0 for color in Color}
        self.eliminated = {}        # Color -> reason (everyone not active)
        self.walking = []           # inactive colors whose king still moves
        self.events = []
        self.notation = []          # [(Color, text)] for the game record
        self._first_walk_castles = []
        self.mate_info = {}         # mated Color -> (credited Color, check shown)
        self.ply = 0
        self.result = None

        self._rng = random.Random(seed)     # picks the walking kings' moves
        self._legal = []
        self._seen = {}
        self._mate_cause = {}       # Color -> mover who made it mate
        self._mated_early = set()   # mated before their turn: "#" owed
        self._anchor = game.turn    # color whose turns the 50-move rule counts
        self._anchor_count = 0
        self._flag_suffix = None    # color whose next walking move gets a T
        self._first_walk = None     # color whose king walks for the first time

        # a game taken from the middle already has walking kings: keep them
        # walking (the points they are owed are then paid as in any game)
        carried = [c for c in getattr(game, "walking", ())
                   if c not in game.active_players]

        for color in Color:
            if color in carried:
                self.eliminated[color] = "resign"
                self.walking.append(color)
            elif color not in game.active_players:
                self.eliminated[color] = "not_playing"

        self._check_material()

        if not self.over:
            self._start_turn()

    # ---------------------------------------------------------------
    # Read access
    # ---------------------------------------------------------------

    @property
    def over(self):
        return self.result is not None

    @property
    def turn(self):
        return self.game.turn

    @property
    def active(self):
        return list(self.game.active_players)

    def legal_moves(self):
        """Legal moves for the player to move ([] once the game is over)."""
        return [] if self.over else list(self._legal)

    def can_claim_win(self, color):
        """
        True if `color` may claim the win now: two players remain, the
        claimer is one of them and leads every other player (including
        eliminated ones) by at least rules.claim_win_lead points.
        """
        if self.over or len(self.game.active_players) != 2:
            return False

        if color not in self.game.active_players:
            return False

        best_other = max(
            self.points[c] for c in Color if c != color
        )

        return self.points[color] - best_other >= self.rules.claim_win_lead

    def worth_claiming(self, color):
        """
        can_claim_win and the claim still leaves `color` first: the other
        player gets live_king_points for every walking king, the claimer's
        own included, so a lead of 21 with a king already walking would
        hand the game over (game 112593760: Red led by 43, Green got +40).
        """
        if not self.can_claim_win(color):
            return False

        other = next(c for c in self.game.active_players if c != color)
        payout = self.rules.live_king_points * (len(self.walking) + 1)

        return self.points[color] > self.points[other] + payout

    # ---------------------------------------------------------------
    # Actions
    # ---------------------------------------------------------------

    def play(self, move):
        if self.over:
            raise ValueError("the game is over")

        legal = {move_key(m): m for m in self._legal}
        key = move_key(move)

        if key not in legal:
            raise ValueError(f"illegal move {key} for {self.turn.name}")

        mover = self.game.turn
        self._make(legal[key], mover, live=mover not in self.walking)

        if not self.over:
            self._start_turn()

    def resign(self, color, reason="resign"):
        """
        Remove a player from the game; their king walks on. Use
        reason="flag" for running out of time. Allowed at any time, not
        only on the player's turn.
        """
        if self.over:
            raise ValueError("the game is over")

        if color not in self.game.active_players:
            raise ValueError(f"{color.name} is not in the game")

        on_turn = self.game.turn == color
        flagged_on_turn = reason == "flag" and on_turn

        if flagged_on_turn:
            # The first walk may be any move the king had before its pieces
            # died, castling included (game 100770855, "O-OT").
            self._first_walk_castles = [
                m for m in self.legal_moves() if m.is_castle
            ]

        if not flagged_on_turn:
            self.notation.append((color, "T" if reason == "flag" else "R"))

        self._eliminate(color, reason)

        if self.over:
            return

        if flagged_on_turn:
            # The clock ran out during the player's own turn: the king
            # walks at once, in that same turn, and its move is written
            # with a T ("Kb10-a11T"). _start_turn() makes that move (or
            # asks for it when walking kings are moved by hand).
            self._flag_suffix = color
            self._first_walk = color
        elif on_turn:
            # Resigning uses up the player's turn; the king walks from
            # the next round on.
            self._end_slot(color)

            if not self.over:
                self._advance()

        if not self.over:
            self._start_turn()

    def flag(self, color):
        self.resign(color, "flag")

    def claim_win(self, color):
        """
        Claim the win: the game ends at once and the other player gets
        live_king_points. Allowed only when can_claim_win(color).
        """
        if not self.can_claim_win(color):
            raise ValueError(f"{color.name} cannot claim the win now")

        self.notation.append((color, "R"))
        self._eliminate(color, "claim_win")

    def end_game(self, reason):
        """End the game as it stands, with no further points."""
        if not self.over:
            self._finish(reason)

    # ---------------------------------------------------------------
    # Turn handling
    # ---------------------------------------------------------------

    def _advance(self):
        """Hand the turn to the next color in the fixed order."""
        game = self.game
        index = TURN_ORDER.index(game.turn)

        game.board.hash = xor_turn(game.board.hash, game.turn)
        game.turn = TURN_ORDER[(index + 1) % len(TURN_ORDER)]
        game.board.hash = xor_turn(game.board.hash, game.turn)

    def _start_turn(self):
        """
        Get the game to a state where an active player is to move and has
        legal moves: walking kings move, colors that are out are skipped,
        and a checkmate or stalemate is resolved (which can chain).
        """
        game = self.game

        while not self.over:
            color = game.turn

            if color in self.walking:
                if not self.walking_king_random:
                    moves = self._walking_moves(color)

                    if self._first_walk is color:
                        # first walk after a timeout: nothing that takes
                        # its own pieces (see _walk)
                        moves = [m for m in moves
                                 if m.captured_piece is None
                                 or m.captured_piece.color is not color]

                        if moves:
                            self._first_walk = None

                    if moves:
                        self._legal = moves
                        return

                self._walk(color)
                continue

            if color not in game.active_players:
                owed = color in self._mated_early
                self._mated_early.discard(color)

                if owed:
                    self.notation.append((color, "#"))

                self._end_slot(color, reset=owed)

                if not self.over:
                    self._advance()

                continue

            moves = generate_all_legal_moves(game, color)

            if moves:
                self._count_position()

                if not self.over:
                    self._legal = moves

                return

            mated = False

            if is_in_check(game.board, color):
                self._checkmated(color)
                mated = True
            else:
                self.notation.append((color, "S"))
                self._award(
                    color,
                    self.rules.stalemate_points,
                    "stalemate",
                    f"{color.name} is stalemated",
                )
                self._eliminate(color, "stalemate")

            if not self.over:
                # A checkmate restarts the 50-move count, like a capture.
                self._end_slot(color, reset=mated)

            if not self.over:
                self._advance()

        self._legal = []

    def _checkmated(self, color, credit=None, slot=True):
        # slot=False: the mate happens on someone else's move; the "#"
        # is written later, in the mated player's own slot.
        if slot:
            self.notation.append((color, "#"))

        if credit is None:
            credit = self._first_attacker_after(color)

        self.mate_info[color] = (credit, slot)

        # Players who are out cannot gain points.
        if credit is not None and credit in self.game.active_players:
            self._award(
                credit,
                self.rules.checkmate_points,
                "checkmate",
                f"{color.name} is checkmated",
            )

        self._eliminate(color, "checkmate")

    def _walk(self, color):
        """
        A walking king's turn: a random legal king move, or, if it has
        none, the end of that king (checkmate: nobody scores; stalemate:
        the pool is split between the active players).
        """
        game = self.game

        if not self.rules.walking_kings_move:
            # Analysis mode: the king stays put and just passes.
            if self._flag_suffix is color:
                self.notation.append((color, "T"))
                self._flag_suffix = None

            self._end_slot(color)

            if not self.over:
                self._advance()

            return

        moves = self._walking_moves(color)

        if self._first_walk is color:
            # The very first walk after a timeout on the player's own turn
            # can only use moves the king had before the pieces died: no
            # capturing its own (now dead) pieces. With none the king stays
            # and the turn passes (a lone "T" in the record; seen on the
            # server, game 111628816 round 126).
            self._first_walk = None
            moves = [m for m in moves
                     if m.captured_piece is None
                     or m.captured_piece.color is not color]

            if not moves:
                if self._flag_suffix is color:
                    self.notation.append((color, "T"))
                    self._flag_suffix = None

                self._end_slot(color)

                if not self.over:
                    self._advance()

                return

        if moves:
            moves.sort(key=move_key)
            self._make(self._rng.choice(moves), color, live=False)
            return

        tail = "T" if self._flag_suffix is color else ""
        self._flag_suffix = None

        if is_in_check(game.board, color):
            self.notation.append((color, "#" + tail))
            credit = self._mate_cause.get(color)
            self.mate_info[color] = (credit, True)

            if (
                credit in game.active_players
                and self.rules.walking_king_checkmate_points
            ):
                self._award(
                    credit,
                    self.rules.walking_king_checkmate_points,
                    "checkmate",
                    f"{color.name}'s walking king is checkmated",
                )
        else:
            self.notation.append((color, "S" + tail))
            active = list(game.active_players)
            each = math.ceil(self.rules.walking_king_stalemate_pool / len(active))

            for player in active:
                self._award(
                    player, each, "stalemate",
                    f"{color.name}'s walking king is stalemated",
                )

        self.walking.remove(color)
        game.walking = list(self.walking)
        self._mate_cause.pop(color, None)
        self.events.append(Event(self.ply, "king_out", color))
        self._end_slot(color)

        if not self.over:
            self._advance()
            self._check_material()

    def _walking_moves(self, color):
        """Legal moves of a walking king (see treerules.walking_king_moves)."""
        moves = list(walking_king_moves(self.game, color))

        if self._first_walk is color:
            moves += [m for m in self._first_walk_castles
                      if m.piece.color is color and m not in moves]

        return moves

    # ---------------------------------------------------------------
    # Making a move
    # ---------------------------------------------------------------

    def _make(self, move, mover, live):
        """
        Make a move for `mover`, score it (only if `live`: walking kings
        score nothing), record it, and hand the turn on.
        """
        game = self.game
        board = game.board

        # (For en passant the captured pawn is not on the destination.)
        victim = (
            move.captured_piece if move.is_en_passant
            else board.piece_at(move.to_square)
        )
        was_pawn = move.piece.type is PieceType.PAWN
        text = move_text(board, move, victim)

        self.ply += 1

        # A king taken (it was left capturable: a move by another player
        # uncovered it) is a checkmate, scored as one, not as a capture.
        king_taken = (
            live and victim is not None and not victim.zombie
            and victim.type is PieceType.KING
        )

        # Dead pieces are worth nothing.
        if live and victim is not None and not victim.zombie \
                and not king_taken:
            self._award(
                mover,
                self.rules.capture_points[victim.type],
                "capture",
                f"{victim.color.name} {victim.type.name} on {victim.square}",
                victim=victim.color,
            )

        in_check_before = {
            c for c in game.active_players if is_in_check(game.board, c)
        } if live else set()

        game.make_move(move)

        if king_taken and victim.color in game.active_players:
            self._checkmated(victim.color, credit=mover, slot=False)
            self._mated_early.add(victim.color)

        checked = []

        if live and not self.over:
            checked = self._checked_kings(mover, in_check_before)
            # Walking kings show in the notation (++) but earn nothing.
            self._award_checks(
                mover, board.piece_at(move.to_square),
                [c for c in checked if c in game.active_players],
            )

        suffix = ""

        if self._flag_suffix is mover:
            suffix, self._flag_suffix = "T", None

        self.notation.append((mover, text + "+" * len(checked) + suffix))

        # A walking king captured outright (it was flagged while in check
        # with no move, so it never got to be mated on its own turn) counts
        # as a checkmate by the capturer (game 112473171: Blue takes Red's
        # walking king, +20).
        if (live and victim is not None
                and victim.type is PieceType.KING
                and victim.color in self.walking):
            vc = victim.color
            self.notation.append((vc, "#"))
            self.mate_info[vc] = (mover, True)

            if (mover in game.active_players
                    and self.rules.walking_king_checkmate_points):
                self._award(
                    mover, self.rules.walking_king_checkmate_points,
                    "checkmate", f"{vc.name}'s walking king is checkmated",
                )

            self.walking.remove(vc)
            game.walking = list(self.walking)
            self._mate_cause.pop(vc, None)
            self.events.append(Event(self.ply, "king_out", vc))

        self._update_mate_states(mover)

        # Capturing a dead piece does not restart the 50-move count
        # (chess.com rule; chess-melee differs, see data/unmatched/).
        captured_live = victim is not None and (
            not victim.zombie or victim.type is PieceType.KING
        )
        self._end_slot(mover, reset=(captured_live or was_pawn))

        if not self.over:
            self._check_material()

        if not self.over:
            self._advance()

    def _end_slot(self, color, reset=False):
        """
        One turn of `color` has passed (it moved, resigned, or was
        skipped because it is out). Drives the 50-move rule, which counts
        the turns of the color that last captured or moved a pawn.
        """
        if reset:
            self._anchor = color
            self._anchor_count = 0
            return

        if color is self._anchor:
            self._anchor_count += 1
            limit = self.rules.no_progress_draw_moves

            if limit and self._anchor_count >= limit and not self.over:
                self._draw("no_progress")

    def _count_position(self):
        """Repetition: count the position with this player to move."""
        game = self.game

        key = (
            compute_hash(game),
            tuple(game.active_players),
            tuple(self.walking),
        )
        self._seen[key] = self._seen.get(key, 0) + 1

        limit = self.rules.repetition_draw

        if limit and self._seen[key] >= limit:
            self._draw("repetition")

    def _check_material(self):
        if (self.over or not self.rules.insufficient_material_draw
                or not self.rules.insufficient_material_multi):
            return

        if self._insufficient_material():
            self._draw("insufficient_material")

    def _insufficient_material(self):
        """
        Only kings left, with any number of players. With exactly two
        players left also a lone knight, two knights, or a lone bishop
        (on the whole board, whoever owns them).
        """
        return insufficient_material(self.game)

    # ---------------------------------------------------------------
    # Points
    # ---------------------------------------------------------------

    def _award(self, color, points, kind, detail="", victim=None):
        self.points[color] += points
        self.events.append(
            Event(self.ply, kind, color, points, detail, victim)
        )

    def _checked_kings(self, mover, already=frozenset()):
        """Active opponents whose king is in check after the move, by any
        piece (a discovered check by a third player counts for the mover:
        chess.com, arena notes Nov 2026)."""
        board = self.game.board
        checked = []

        for color in list(self.game.active_players) + list(self.walking):
            if color is mover:
                continue

            king = board.king_of(color)

            if king is None:
                continue

            # In check now by one of the mover's pieces, or newly in check
            # by any piece (discovered: chess.com server notation).
            newly = color not in already and _attacked_by_any_other_color(
                board, king.square, color
            )
            by_mover = (
                color in self.game.active_players
                and is_square_attacked(board, king.square, mover)
            )

            if newly or by_mover:
                checked.append(color)

        return checked

    def _award_checks(self, mover, moved_piece, checked):
        """
        Points for one move that leaves two or three opponents' kings in
        check (direct or discovered). A queen of either kind earns the
        smaller amounts.
        """
        if len(checked) < 2:
            return

        is_queen = moved_piece.type in QUEENS

        table = (
            self.rules.double_check_points
            if len(checked) == 2
            else self.rules.triple_check_points
        )

        self._award(
            mover,
            table[1] if is_queen else table[0],
            "multi_check",
            f"checks {', '.join(c.name for c in checked)}",
        )

    def _update_mate_states(self, mover):
        """
        Checkmate is only declared on the mated player's own turn, but
        the points go to the player whose move made it a checkmate: the
        move after which that king was in check with no legal move. If
        it stays checkmated through later moves (other players checking
        it too), the first of those moves keeps the credit; if the mate
        is broken and made again, the player who makes it again gets it.
        """
        game = self.game

        # A walking king mated by this move is out at once, like a live
        # king (game 112075097: Yellow mates Blue's walking king, Red takes
        # the queen before Blue's turn, and Blue still never moves again).
        for color in list(self.walking):
            if (is_in_check(game.board, color)
                    and not self._walking_moves(color)):
                self.notation.append((color, "#"))
                self.mate_info[color] = (mover, True)

                if (
                    mover in game.active_players
                    and self.rules.walking_king_checkmate_points
                ):
                    self._award(
                        mover,
                        self.rules.walking_king_checkmate_points,
                        "checkmate",
                        f"{color.name}'s walking king is checkmated",
                    )

                self.walking.remove(color)
                game.walking = list(self.walking)
                self._mate_cause.pop(color, None)
                self.events.append(Event(self.ply, "king_out", color))
            else:
                self._mate_cause.pop(color, None)

        while not self.over:
            mated = [
                c for c in game.active_players
                if c is not mover and is_in_check(game.board, c)
                and not generate_all_legal_moves(game, c)
            ]

            if not mated:
                break

            # Checkmate counts at once, when the mating move is played,
            # not when the mated player's turn comes round.
            for color in mated:
                if self.over or color not in game.active_players:
                    continue

                self._checkmated(color, credit=mover, slot=False)
                self._mated_early.add(color)

    def _first_attacker_after(self, mated):
        """
        Fallback when no move is on record (a game started from a
        position that is already checkmate): the first active player
        after the mated one in turn order who attacks that king.
        """
        board = self.game.board
        king = board.king_of(mated)

        if king is None:
            return None

        start = TURN_ORDER.index(mated)

        for step in range(1, len(TURN_ORDER)):
            candidate = TURN_ORDER[(start + step) % len(TURN_ORDER)]

            if candidate in self.game.active_players and is_square_attacked(
                board, king.square, candidate
            ):
                return candidate

        return None

    # ---------------------------------------------------------------
    # Elimination and game end
    # ---------------------------------------------------------------

    def _eliminate(self, color, reason):
        game = self.game

        for piece in game.board.pieces_of_color(color):
            piece.zombie = True

        game.active_players = [
            c for c in game.active_players if c != color
        ]
        self.eliminated[color] = reason
        game.board.set_en_passant(color, None)
        self._mate_cause.pop(color, None)
        self.events.append(
            Event(self.ply, "eliminated", color, 0, reason)
        )

        if reason in WALKING_REASONS or reason == "claim_win":
            self.walking.append(color)
            game.walking = list(self.walking)

        if len(game.active_players) == 1:
            survivor = game.active_players[0]
            lone_king = all(
                p.type is PieceType.KING or p.zombie
                for p in game.board.pieces_of_color(survivor)
            )

            if (self.rules.insufficient_material_draw
                    and lone_king and self.walking
                    and reason != "claim_win"):
                # The last active player has only a king left and the
                # others' pieces are dead: kings only, a draw (game
                # 111919199: Green timed out, "insuff. material; Yellow +10,
                # Green +10"); walking kings on the board share too.
                # Who gets what (games 111919199 and 111804827): the
                # survivor and the player who just timed out get the draw
                # points; the survivor also gets live_king_points for every
                # OTHER walking king still on the board ("Blue +30,
                # Yellow +10": 10 + 20 for Green's king from earlier).
                for other in self.walking:
                    if other != color:
                        self._award(
                            survivor, self.rules.live_king_points,
                            "live_king",
                            f"{other.name} king still on the board",
                        )

                for who in (survivor, color):
                    self._award(who, self.rules.draw_points, "draw",
                                "insufficient_material")

                self._finish("insufficient_material")
            else:
                self._last_player_standing(reason)
        else:
            self._check_material()

    def _last_player_standing(self, final_reason):
        survivor = self.game.active_players[0]

        # A claimed win scores like a resignation (game 112593760: Red
        # claimed with Yellow's king already walking, "Green +40"): the
        # survivor gets 20 for every walking king, the claimer's included.
        for color in self.walking:
            self._award(
                survivor,
                self.rules.live_king_points,
                "live_king",
                f"{color.name} king still on the board",
            )

        self._finish("claim_win" if final_reason == "claim_win"
                     else "last_standing")

    def _draw(self, reason):
        active = self.game.active_players
        points = self.rules.draw_points

        if reason == "insufficient_material" and len(active) >= 2:
            # Every king on the board is out of play at once: the 20 points
            # for each king but the last go to the players still in, shared
            # equally. Two players: 10 each; three players with a fourth
            # king walking: 20 each (game 107501385). Unverified when the
            # share is not a whole number.
            kings = len(active) + len(self.walking)
            points = round(
                self.rules.live_king_points * (kings - 1) / len(active)
            )

        for color in active:
            self._award(color, points, "draw", reason)

        self._finish(reason)

    def _finish(self, reason):
        placements, ranking = compute_placements(self.points)

        self.result = GameResult(
            points=dict(self.points),
            placements=placements,
            ranking=ranking,
            reason=reason,
            plies=self.ply,
        )
        self._legal = []