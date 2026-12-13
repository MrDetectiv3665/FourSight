"""Stage 1 of opponent modelling: a table of every human move choice.

For each non-walking move of each game, the features of EVERY legal move
(the bot's own ordering features, foursight.ordering._move_features) and
which one the player chose. Written as one pickle; tools/opp_model.py reads it.

    python tools/opp_dataset.py [--games DIR] [--out data/opp_moves.pkl] [--limit N]

Per row: game id, ply, colour, player name, Elo, the clock left and the
number of own moves played (from clock records when the game has them), the
chosen index and a feature matrix (moves x features). Games are replayed with
foursight.replay; Match.play is wrapped so the legal moves are scored just
before each move is made.
"""

import argparse
import glob
import os
import pickle
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from foursight import match as M  # noqa: E402
from foursight.ordering import _move_features, combine  # noqa: E402
from foursight.pieces import PieceType  # noqa: E402
from foursight.replay import replay  # noqa: E402

KINDS = ["PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING"]
NAMES = (["k_" + k.lower() for k in KINDS]
         + ["mate", "checked", "blunder", "gain", "live_victim", "dead_victim",
            "promotion", "castle", "from_loss", "to_loss", "threat",
            "centre_gain", "mobility_gain", "piece_points", "order_score",
            "order_rank", "escape", "free_capture", "n_moves_log"])


def vector(f, kind_name, score, rank, n):
    k = {"DENOTED_QUEEN": "QUEEN"}.get(kind_name, kind_name)
    row = [1.0 if k == x else 0.0 for x in KINDS]

    if f.get("mate"):
        extra = [1.0, f.get("checked", 1)] + [0.0] * 14
    else:
        extra = [0.0, f["checked"], float(f["blunder"]), f["gain"],
                 float(f["live_victim"]), float(f["dead_victim"]),
                 float(f["promotion"]), float(f["castle"]), f["from_loss"],
                 f["to_loss"], f["threat"], f["centre_gain"],
                 f["mobility_gain"], f["piece_points"], 0.0, 0.0]

    row += extra
    row[len(KINDS) + 14] = score
    row[len(KINDS) + 15] = rank
    row += [1.0 if (not f.get("mate") and f["from_loss"] > f["to_loss"]) else 0.0,
            1.0 if (not f.get("mate") and f["live_victim"] and f["to_loss"] == 0) else 0.0,
            np.log(n)]
    return row


def tags(text):
    return dict(re.findall(r'^\[(\w+) "([^"]*)"\]', text, re.M))


def clock_by_ply(text, path):
    """{ply before the move: (clock after the move, seconds used)} from a clock
    record, else None. Seconds used = clock before + increment - clock after
    (a delay control counts no increment)."""
    if "[%clk" not in text:
        return None

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    import clock_usage as cu

    plies = {}

    def note(number, entry, match):
        plies[number] = match.ply

    try:
        replay(text, on_entry=note)
        tags_, base, inc, rows = cu.read(path)
    except Exception:
        return None

    # the tokens come in entry order; `read` kept them as rows only when the
    # entries lined up with the replay, so redo the pairing from the text
    tokens = []

    for line in text.splitlines():
        if re.match(r"^\d+\.", line):
            for m in cu.TOKEN.finditer(line):
                tokens.append((int(m["h"]) * 3600 + int(m["m"]) * 60 + float(m["s"]), m["move"]))

    if len(tokens) != len(cu.entries(text)):
        return None

    last = {}
    out = {}
    movers = cu._movers(text)

    for i, (clk, move) in enumerate(tokens, 1):
        who = movers[i - 1] if movers and i - 1 < len(movers) else None
        before = last.get(who, base)
        last[who] = clk

        if clk == 0 or "&K" in move:
            continue

        if i in plies:
            out[plies[i] - 1] = (who, before, clk, max(before + inc - clk, 0.0), base)

    return out


_BOT = {}


def engine_scores(match, legal, depth):
    """Search score for the mover of each legal move (native, `depth` plies);
    None if the library cannot score it. Blunders (-inf) become -2."""
    if depth <= 0:
        return None

    from foursight.botspecs import make_factory

    bot = _BOT.get("bot")

    if bot is None:
        bot = _BOT["bot"] = make_factory("placement:auto:nobook")(1)

    game = match.game
    bot._prepare(match)
    game.root_color = game.turn
    game.root_ply = len(game.history)
    moves = sorted(legal, key=M.move_key)
    from foursight.ordering import order_tiered

    order_tiered(game, moves)
    bot._native_sync(game)

    if bot._native_q is None:
        return None

    scores = bot._root_scores(game, moves, depth)
    by = {M.move_key(m): (-2.0 if s == float("-inf") else float(s))
          for m, s in zip(moves, scores)}
    return [by[M.move_key(m)] for m in legal]


def engine_columns(raw):
    """gap to the best, rank, is-best, clipped gap, for each legal move."""
    s = np.array(raw)
    best = s.max()
    order = np.argsort(-s)
    rank = np.empty(len(s))
    rank[order] = np.arange(len(s)) / max(len(s) - 1, 1)
    gap = s - best
    return np.stack([np.maximum(gap, -1.0), rank, (gap > -1e-9).astype(float),
                     np.log1p(-np.maximum(gap, -1.0))], axis=1).astype(np.float32)


def one_game(job):
    path, depth = job
    text = open(path, encoding="utf-8").read()
    t = tags(text)
    gid = re.search(r"(\d+)", os.path.basename(path)).group(1)
    rows = []
    state = {"own": {}}
    last_capturer = {}
    from opp_target import target_matrix
    clocks = clock_by_ply(text, path)
    original = M.Match.play

    def play(self, move):
        who = self.turn

        if not self.over and who not in self.walking:
            legal = self.legal_moves()
            chosen = M.move_key(move)

            if len(legal) > 1:
                feats = []

                for m in legal:
                    f = _move_features(self.game, m)
                    feats.append((m, f, combine(f)))

                order = sorted(range(len(legal)), key=lambda i: -feats[i][2])
                rank = {i: r / max(len(legal) - 1, 1) for r, i in enumerate(order)}
                mat = np.array([
                    vector(f, m.piece.type.name, s, rank[i], len(legal))
                    for i, (m, f, s) in enumerate(feats)], dtype=np.float32)
                idx = [i for i, (m, _f, _s) in enumerate(feats)
                       if M.move_key(m) == chosen]

                if idx:
                    n = state["own"].get(who.name, 0)
                    raw = engine_scores(self, legal, depth)
                    c = clocks.get(self.ply) if clocks else None
                    prior = state.get("prior", {}).get(who.name)
                    rows.append(dict(
                        game=gid, ply=self.ply, color=who.name, own=n,
                        player=t.get(who.name.title()),
                        elo=float(t.get(who.name.title() + "Elo", 0) or 0),
                        chosen=idx[0], x=mat,
                        t=target_matrix(self, legal, last_capturer),
                        e=None if raw is None else engine_columns(raw),
                        # clock BEFORE this move: what the player had left, the
                        # seconds the previous move took, and the control
                        cl=None if (c is None) else (c[1] / c[4], prior if prior is not None else 0.0, c[4]),
                        used=None if c is None else c[3]))

                    if c is not None:
                        state.setdefault("prior", {})[who.name] = c[3]

            state["own"][who.name] = state["own"].get(who.name, 0) + 1

        if (not self.over and move.captured_piece is not None
                and not move.captured_piece.zombie):
            last_capturer[move.captured_piece.color] = who

        return original(self, move)

    M.Match.play = play

    try:
        replay(text)
    except Exception as exc:
        print(f"{gid}: replay stopped ({str(exc)[:70]}); {len(rows)} moves kept", flush=True)
    finally:
        M.Match.play = original

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--out", default="data/opp_moves2.pkl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--engine-depth", type=int, default=2,
                    help="native search depth for each position's move scores (0 off)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.games, "game_*.*")))
    files = [f for f in files if "114294384" not in f]

    if a.limit:
        files = files[:a.limit]

    with Pool(a.processes) as pool:
        out = []

        for i, rows in enumerate(pool.imap_unordered(one_game, [(f, a.engine_depth) for f in files]), 1):
            out.extend(rows)
            print(f"[{i}/{len(files)}] {len(out)} moves", flush=True)

    pickle.dump({"names": NAMES, "rows": out}, open(a.out, "wb"))
    print("wrote", a.out, len(out), "moves,", len({r['game'] for r in out}), "games")


if __name__ == "__main__":
    main()
