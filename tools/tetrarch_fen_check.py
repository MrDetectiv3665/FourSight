"""Does a Tetrarch board rebuilt from OUR position (FEN4) have our legal moves?

    TETRARCH_DIR=/path/to/Tetrarch-main python tools/tetrarch_fen_check.py [STRIDE] [FILES...]

Replays the games (default data/games/*.txt), every STRIDE plies (default 4)
builds the position with foursight.external.tetrarch_board_from_match, sends
it through FEN4 text and back, and compares the legal moves of the side to
move with ours. Stops a game at its first walking king.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ["TETRARCH_DIR"])

from foursight import match as M  # noqa: E402
from foursight.external import tetrarch_board_from_match  # noqa: E402
from foursight.replay import replay  # noqa: E402
from tetrarch import game as G, movegen as gen  # noqa: E402
from tetrarch.board import Board, MODE_FFA, move_str  # noqa: E402
import tetrarch.board as tb  # noqa: E402

stride = int(sys.argv[1]) if len(sys.argv) > 1 else 4
files = sys.argv[2:] or sorted(glob.glob("data/games/game_*.txt"))


def ours(m):
    k = M.move_key(m)
    return k[0] + k[1]


def theirs(m):
    return move_str(m).rstrip("abcdefghijklmnpqrt")


checked = bad = 0
kinds = {}

for f in files:
    st = {"n": 0, "stop": False, "first": None}
    orig = M.Match.play

    def play(self, move, st=st):
        if not st["stop"] and not self.walking:
            st["n"] += 1

            if st["n"] % stride == 0:
                b = tetrarch_board_from_match(tb, self)
                G.resolve(b)
                b = Board.from_fen4("".join(b.to_fen4().split()), MODE_FFA)
                mine = {ours(m) for m in self.legal_moves()}
                th = {theirs(m) for m in gen.gen_legal(b)}
                st["checked"] = st.get("checked", 0) + 1

                if mine != th:
                    st["bad"] = st.get("bad", 0) + 1
                    st["first"] = st["first"] or (self.ply, self.turn.name, sorted(mine - th)[:4],
                                                  sorted(th - mine)[:4], b.turn, b.alive)
        else:
            st["stop"] = True

        return orig(self, move)

    M.Match.play = play

    try:
        replay(open(f).read())
    except Exception:
        pass

    M.Match.play = orig
    checked += st.get("checked", 0)
    bad += st.get("bad", 0)

    if st.get("bad"):
        print(os.path.basename(f), st.get("bad"), "of", st.get("checked"), st["first"])

print(checked, "positions compared,", bad, "differ")
