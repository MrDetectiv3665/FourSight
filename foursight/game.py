from foursight.board import Board
from foursight.pieces import Piece, PieceType, PieceState
from foursight.history import MoveRecord
from foursight.pieces import Color
from foursight.searchstats import SearchStats
from foursight.zobrist import xor_castle_right, xor_piece, xor_turn
from foursight.transposition import TranspositionTable
from foursight.scoring import DEFAULT_CAPTURE_POINTS, ScoringRules
from foursight.rules import _attacked_by_any_other_color, is_square_attacked
class Game:

    def __init__(self):
        self.board = Board()

        self.history = []

        self.turn = Color.RED

        self.search_stats = SearchStats()
        self.active_players = [
            Color.RED,
            Color.BLUE,
            Color.YELLOW,
            Color.GREEN,
        ]
        self.tt = TranspositionTable()

        # Capture points scored so far, kept by make_move / undo_move so
        # the search can see them. Match keeps the authoritative points
        # (mates, checks, draws...) and copies them in before a search.
        # Dead pieces are worth nothing.
        self.points = {color: 0 for color in Color}
        self.capture_points = dict(DEFAULT_CAPTURE_POINTS)

        # Which evaluation the search uses: "classic" (evaluation.py) or
        # "placement" (placement.py, with eval_params).
        # Rules the plain search normally cannot see. When
        # rules_in_search is True, make_move also scores the bonus for
        # checking two or three kings at once (undo_move takes it back),
        # and the placement evaluation scores an insufficient-material
        # draw. Match turns this off: it awards those points itself.
        self.rules_in_search = False
        defaults = ScoringRules()
        self.check_points = {
            2: defaults.double_check_points,
            3: defaults.triple_check_points,
        }
        self.draw_points = defaults.draw_points

        # Extra plies of capture-only search at the end of the main
        # search (see search.quiesce). 0 = none.
        self.q_depth = 0
        # perf_counter() time after which search() raises SearchTimeout
        # (None = no limit). See foursight.search.
        self.deadline = None
        # Leave out moves that are obvious blunders (foursight.blunders).
        self.prune_blunders = False
        # Capture resolution: a player passing is taken to save their most
        # threatened piece (it can just move), see search.quiesce.
        self.escape_threats = False
        self.escaped = set()
        # Tiered ordering (foursight.ordering) at every node, and only the
        # first `beam` moves of each node searched (None = all of them).
        self.tiered_ordering = False
        # Expected places added to a leaf that repeats an earlier position.
        self.repeat_penalty = 0.03
        self.beam = None
        # Narrower beams further from the root: beam_schedule[k] for the
        # nodes k+1 plies below it (the last entry for all deeper ones).
        self.beam_schedule = None
        # Native search only: order a node's remembered best move first
        # before the beam (spec token `ttmove`); the Python search ignores it.
        self.tt_move = False
        # Exchanges (blunders.exchange_loss) count only legal captures: not a
        # pinned piece, not a side in check that the capture does not save, not
        # a king into an attacked square (spec token `legalx`).
        self.legal_exchange = False
        self.root_len = 0           # len(history) at the root of the search
        self.prune_min_loss = 2

        # Rules seen by the search when rules_in_search is on (see
        # foursight.treerules); SearchPlayer copies them from the Match.
        self.rep_counts = {}            # repetition key -> times seen
        self.rep_limit = defaults.repetition_draw
        self.anchor = None              # colour whose turns count for 50-move
        self.anchor_count = 0
        self.no_progress_limit = defaults.no_progress_draw_moves
        self.claim_lead = defaults.claim_win_lead
        self.live_king_points = defaults.live_king_points
        self.insufficient_draw = True   # the Match enforces that rule
        self.walking = []               # colours whose kings walk at random
        self.walking_kings_move = defaults.walking_kings_move
        self.walking_stalemate_pool = defaults.walking_king_stalemate_pool

        # At most this many captures (best-ordered first) are tried at
        # each capture-resolution node.
        self.q_breadth = 3
        self.claim_always = True        # a player who can claim the win does
                                        # (every bot and engine here does)
        self.no_claim = False           # spec `noclaim`: below the root only
                                        # root_color can claim the win (an
                                        # opponent that does not, as in melee
                                        # games, would otherwise end every
                                        # line as a flat decided place)
        self.cheap_order = False        # order below the root without make/undo
        self.quick_q_order = False      # order captures without make/undo
        self.q_filter = False           # quiescence: skip losing captures
        self.coop = 0.0                 # opponents' moves lean toward helping root_color
        self.root_color = None          # the player the search is for
        self.q_evade = False            # quiescence: a checked player may not pass
        self.chk_ext = 0                # extra plies when the mover is in check
        self.ext_used = 0               # ...used on the line being searched
        # Exact alpha-beta for two players (search.py): with two players
        # left the totals sum to at most CUT_SUM, so a child that already
        # has a move good enough for its player cannot be what the parent
        # picks. `cut` hands the child its cutoff.
        self.cut_enabled = True
        self.cut = None

        self.evaluator = "classic"
        self.eval_params = None

    def next_turn(self):
        order = [
            Color.RED,
            Color.BLUE,
            Color.YELLOW,
            Color.GREEN,
        ]

        index = order.index(self.turn)
        self.board.hash = xor_turn(
            self.board.hash,
            self.turn,
        )

        # Next player in order who is still in the game. (If nobody is
        # left in active_players, fall back to plain rotation.)
        next_color = order[(index + 1) % len(order)]

        for step in range(1, len(order) + 1):
            candidate = order[(index + step) % len(order)]

            if candidate in self.active_players:
                next_color = candidate
                break

        self.turn = next_color
        self.board.hash = xor_turn(
            self.board.hash,
            self.turn,
        )

    def _set_piece_type(self, piece, new_type):
        """
        Change a piece's type on the board without desyncing the hash.

        The hash key depends on (color, type, square), so the old key
        must be XORed out before the type changes and the new key XORed
        in afterwards.
        """
        self.board.hash = xor_piece(self.board.hash, piece)
        piece.type = new_type
        self.board.hash = xor_piece(self.board.hash, piece)

    def make_move(self, move):
        board = self.board
        mover = move.piece.color

        if move.is_en_passant:
            # The captured pawn is NOT on the destination square.
            captured = move.captured_piece
            captured_square = captured.square
        else:
            captured = board.piece_at(move.to_square)
            captured_square = move.to_square if captured is not None else None

        gained = (
            0 if captured is None or captured.zombie
            else self.capture_points[captured.type]
        )

        if (
            captured is not None and captured.type is PieceType.KING
            and self.evaluator == "placement"
        ):
            gained = 0          # a king taken is a checkmate, scored as one
                                # (search.mated_by_last_move), not a capture

        record = MoveRecord(
            points_gained=gained,
            move=move,
            previous_turn=self.turn,
            captured_piece=captured,
            previous_has_moved=move.piece.has_moved,
            previous_piece_type=move.piece.type,
            previous_promoted=move.piece.promoted,
            captured_square=captured_square,
            previous_ep=board.ep_targets.get(mover),
        )

        self.points[mover] += gained

        if captured is not None:
            board.remove_piece(captured_square)

        board.move_piece(
            move.from_square,
            move.to_square
        )

        if move.is_castle:
            rook = move.rook
            record.rook_from = rook.square
            record.rook_previous_has_moved = rook.has_moved
            board.move_piece(rook.square, move.rook_to)

        if move.promotion is not None:
            promoted_piece = board.piece_at(move.to_square)

            self._set_piece_type(promoted_piece, move.promotion)
            promoted_piece.promoted = True

        # En passant right: the mover's old one ends with this move; a
        # pawn double step creates a new one.
        new_ep = None

        if move.piece.type is PieceType.PAWN:
            r0, c0 = board._name_to_coords(move.from_square)
            r1, c1 = board._name_to_coords(move.to_square)

            if abs(r1 - r0) == 2 or abs(c1 - c0) == 2:
                passed = board._coords_to_name(
                    (r0 + r1) // 2, (c0 + c1) // 2
                )
                new_ep = (passed, move.to_square)

        board.set_en_passant(mover, new_ep)

        if self.rules_in_search:
            bonus = self._multi_check_points(mover, move.piece)

            if bonus:
                record.points_gained += bonus
                self.points[mover] += bonus

        self.history.append(record)

    def _multi_check_points(self, mover, moved_piece):
        """Points for leaving two or three opponents' kings in check."""
        board = self.board
        checked = 0
        left = len(self.active_players) - 1     # opponents not yet looked at

        for color in self.active_players:
            if color is mover:
                continue

            left -= 1
            king = board.king_of(color)

            # The search counts the mover's own attacks only (the match
            # also counts a king newly checked by another player's piece
            # after a discovered line: too costly to track here).
            if king is not None and is_square_attacked(
                board, king.square, mover
            ):
                checked += 1

            if checked + left < 2:
                return 0                # two checks are out of reach

        if checked < 2:
            return 0

        table = self.check_points[min(checked, 3)]
        queen = moved_piece.type in (
            PieceType.QUEEN, PieceType.DENOTED_QUEEN
        )

        return table[1] if queen else table[0]

    def undo_move(self):
        record = self.history.pop()
        move = record.move
        board = self.board

        # Restore the side to move, keeping the hash in step.
        board.hash = xor_turn(board.hash, self.turn)
        self.turn = record.previous_turn
        board.hash = xor_turn(board.hash, self.turn)

        board.set_en_passant(move.piece.color, record.previous_ep)
        self.points[move.piece.color] -= record.points_gained

        # Castling: put the rook back first.
        if move.is_castle:
            rook = move.rook
            board.move_piece(move.rook_to, record.rook_from)
            rook.has_moved = record.rook_previous_has_moved

            if not rook.has_moved:
                board.hash = xor_castle_right(board.hash, rook)

        # Undo a promotion BEFORE moving the piece back, so the hash
        # key being removed at the destination matches the type that
        # was hashed there.
        piece = board.piece_at(move.to_square)

        if piece.type != record.previous_piece_type:
            self._set_piece_type(piece, record.previous_piece_type)

        piece.promoted = record.previous_promoted

        # Move the piece back
        board.move_piece(
            move.to_square,
            move.from_square
        )

        piece.has_moved = record.previous_has_moved

        if not piece.has_moved:
            board.hash = xor_castle_right(board.hash, piece)

        # Restore captured piece (on ITS square: not the destination
        # for en passant)
        if record.captured_piece is not None:
            captured = record.captured_piece

            captured.state = PieceState.ACTIVE
            captured.square = record.captured_square

            board.add_piece(captured)
