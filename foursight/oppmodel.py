"""Opponent move model (pure Python, no numpy): P(reply) for the player to move.

Loads data/opp_model.json (tools/opp_calibrate.py): a conditional logit over
the legal moves, then an isotonic map of the top move's probability (the logit
alone is overconfident). Features are the same as tools/opp_dataset.py:

    25 move features   foursight.ordering._move_features (+ ordering score, rank)
     3 history         same piece kind / capture / check as that player's last move
     4 engine          gap to the best shallow score, rank, is-best, log gap
     7 context         phase, free captures, capture gain, mate and check x phase
    12 flag x engine   six move flags times the clipped gap and times is-best

The engine scores are depth 1 below the reply (what `_score_root` at depth 2
gives the replier), from the native library (NativeGame.reply_values). Two
approximations against the training data, both small: the training scores
carried the savethreat / book overlays, these are raw; and the history "check"
column is left 0 (the previous move's check status is not kept).
"""

import bisect
import json
import math
import os

from foursight.ordering import _move_features, combine

KINDS = ["PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING"]
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "opp_model.json")
SEAT_PATH = os.path.join(os.path.dirname(PATH), "opp_seat.json")
_CACHE = {}
_SEAT = {}
_SEATS = ["RED", "BLUE", "YELLOW", "GREEN"]


def seat_theta(path=None):
    """Log-odds added to a capture of a live piece, by the seat of its owner
    (next / across / previous the replier), for pieces under / over
    `big_points`; fitted by tools/opp_seat.py. None when the file is missing."""
    path = path or SEAT_PATH

    if path not in _SEAT:
        _SEAT[path] = json.load(open(path)) if os.path.exists(path) else None

    return _SEAT[path]


def phase_theta(theta, ply):
    """theta for the phase of the game `ply` falls in (the plain theta when
    it has no phases or ply is None)."""
    if ply is None or not theta.get("phases"):
        return theta

    for ph in theta["phases"]:
        if ply < ph["until"]:
            return {**theta, "small": ph["small"], "big": ph["big"]}

    ph = theta["phases"][-1]

    return {**theta, "small": ph["small"], "big": ph["big"]}


def load(path=None):
    path = path or PATH

    if path not in _CACHE:
        _CACHE[path] = OppModel(json.load(open(path)))

    return _CACHE[path]


def move_vector(f, kind_name, score, rank, n):
    """One legal move's 25 raw features (tools/opp_dataset.vector)."""
    k = {"DENOTED_QUEEN": "QUEEN"}.get(kind_name, kind_name)
    row = [1.0 if k == x else 0.0 for x in KINDS]

    if f.get("mate"):
        extra = [1.0, float(f.get("checked", 1))] + [0.0] * 14
    else:
        extra = [0.0, float(f["checked"]), float(f["blunder"]), float(f["gain"]),
                 float(f["live_victim"]), float(f["dead_victim"]),
                 float(f["promotion"]), float(f["castle"]), float(f["from_loss"]),
                 float(f["to_loss"]), float(f["threat"]), float(f["centre_gain"]),
                 float(f["mobility_gain"]), float(f["piece_points"]), 0.0, 0.0]

    row += extra
    row[len(KINDS) + 14] = score
    row[len(KINDS) + 15] = rank
    row += [1.0 if (not f.get("mate") and f["from_loss"] > f["to_loss"]) else 0.0,
            1.0 if (not f.get("mate") and f["live_victim"] and f["to_loss"] == 0) else 0.0,
            math.log(n)]

    return row


def engine_columns(raw):
    """gap clipped at -1, rank, is-best, log1p(-gap) for each move."""
    best = max(raw)
    n = len(raw)
    order = sorted(range(n), key=lambda i: -raw[i])
    rank = [0.0] * n

    for r, i in enumerate(order):
        rank[i] = r / max(n - 1, 1)

    out = []

    for i, s in enumerate(raw):
        gap = s - best
        g = max(gap, -1.0)
        out.append([g, rank[i], 1.0 if gap > -1e-9 else 0.0, math.log1p(-g)])

    return out


class OppModel:
    def __init__(self, d):
        self.names = d["names"]
        self.scale = d["scale"]
        self.w = d["weights"]
        self.map_x = d["map_x"]
        self.map_y = d["map_y"]
        self.ix = {n: i for i, n in enumerate(self.names)}

    # ---- features -------------------------------------------------------

    def move_rows(self, game, moves):
        """Raw 25-column rows for the legal `moves` (a list, any order)."""
        feats = []

        for m in moves:
            f = _move_features(game, m)
            feats.append((m, f, combine(f)))

        n = len(moves)
        order = sorted(range(n), key=lambda i: -feats[i][2])
        rank = [0.0] * n

        for r, i in enumerate(order):
            rank[i] = r / max(n - 1, 1)

        return [move_vector(f, m.piece.type.name, s, rank[i], n)
                for i, (m, f, s) in enumerate(feats)]

    def history(self, game, color):
        """(kind index or None, was a capture) of `color`'s last move."""
        for rec in reversed(game.history):
            if rec.previous_turn == color:
                k = {"DENOTED_QUEEN": "QUEEN"}.get(rec.previous_piece_type.name,
                                                   rec.previous_piece_type.name)

                return (KINDS.index(k) if k in KINDS else None,
                        1.0 if rec.points_gained > 0 else 0.0)

        return None

    def features(self, rows, prev, engine, ply):
        """The 51-column matrix (list of lists) for one decision."""
        ix = self.ix
        n = len(rows)
        free = [1.0 if (r[ix["live_victim"]] > 0 and r[ix["to_loss"]] == 0) else 0.0
                for r in rows]
        nfree = sum(free)
        gain = [r[ix["gain"]] for r in rows]
        top = max(gain)
        phase = ply / 300.0
        out = []

        for i, r in enumerate(rows):
            x = [v / s for v, s in zip(r, self.scale)]

            if prev is None or prev[0] is None:
                h = [0.0, 0.0, 0.0]
            else:
                h = [r[prev[0]], r[ix["live_victim"]] * prev[1], 0.0]

            e = engine[i]
            chk = 1.0 if r[ix["checked"]] > 0 else 0.0
            ctx = [free[i] * phase, free[i] * math.log1p(nfree),
                   (gain[i] - top) / 9.0 * (1.0 if gain[i] > 0 else 0.0),
                   free[i] * (1.0 if nfree > 1 else 0.0), r[ix["mate"]] * phase,
                   chk, chk * phase]
            flags = [1.0 if r[ix["mate"]] > 0 else 0.0, chk,
                     1.0 if r[ix["live_victim"]] > 0 else 0.0, free[i],
                     1.0 if r[ix["promotion"]] > 0 else 0.0,
                     1.0 if r[ix["castle"]] > 0 else 0.0]
            out.append(x + h + e + ctx + [f * e[0] for f in flags]
                       + [f * e[2] for f in flags])

        return out

    # ---- probabilities --------------------------------------------------

    def top_map(self, p):
        """The isotonic map (np.interp with clipping), floored/capped."""
        xs, ys = self.map_x, self.map_y

        if p <= xs[0]:
            q = ys[0]
        elif p >= xs[-1]:
            q = ys[-1]
        else:
            j = bisect.bisect_right(xs, p)
            x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
            q = y0 if x1 == x0 else y0 + (y1 - y0) * (p - x0) / (x1 - x0)

        return min(max(q, 0.001), 0.999)

    def probabilities(self, matrix):
        """Calibrated probabilities over the rows of `matrix`."""
        w = self.w
        s = [sum(a * b for a, b in zip(row, w)) for row in matrix]
        m = max(s)
        e = [math.exp(v - m) for v in s]
        z = sum(e)
        p = [v / z for v in e]

        if len(p) < 2:
            return p

        t = max(range(len(p)), key=lambda i: p[i])
        q = self.top_map(p[t])
        rest = max(1 - p[t], 1e-9)
        out = [v * (1 - q) / rest for v in p]
        out[t] = q

        return out

    def apply_seat(self, game, replies, color, probs, theta, ply=None, pair=None):
        """Reweights `probs` by exp(theta) for each capture of a live piece,
        by the seat of its owner and the piece's points, then renormalises.
        With `ply` and a "phases" list in theta ([{"until": ply, "small":,
        "big":}, ...], fitted by tools/opp_seat.py) the terms of that phase
        of the game are used: the seat effect is strong early, nil late."""
        pair_cfg = theta.get("pair") if pair else None
        theta = phase_theta(theta, ply)
        out = []
        me = _SEATS.index(color.name)

        for m, p in zip(replies, probs):
            c = m.captured_piece
            adj = 0.0

            if c is not None and not c.zombie and c.color is not color:
                k = (_SEATS.index(c.color.name) - me) % 4

                if k:
                    big = game.capture_points.get(c.type, 0) >= theta["big_points"]
                    adj = theta["big" if big else "small"][k - 1]

                    if pair_cfg:
                        clip = pair_cfg.get("clip", 3.0)
                        mine = min(max(pair.get((color.name, c.color.name), 0.0), -clip), clip)
                        theirs = min(max(pair.get((c.color.name, color.name), 0.0), -clip), clip)
                        adj += pair_cfg["mine"] * mine + pair_cfg["theirs"] * theirs

            out.append(p * math.exp(adj))

        z = sum(out)

        return [v / z for v in out] if z > 0 else probs

    def reply_distribution(self, game, replies, color, ply, shallow, seat=False, pair=None):
        """Probabilities for `replies` (all the legal moves of `color`, the
        position as the replier sees it) given their shallow engine scores
        (-inf for a move the search rules out)."""
        raw = [-2.0 if s == float("-inf") else s for s in shallow]
        rows = self.move_rows(game, replies)
        matrix = self.features(rows, self.history(game, color),
                               engine_columns(raw), ply)

        probs = self.probabilities(matrix)
        theta = seat_theta() if seat else None

        return self.apply_seat(game, replies, color, probs, theta, ply, pair) if theta else probs