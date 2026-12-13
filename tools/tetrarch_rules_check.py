"""Legal moves of our rules against Tetrarch's, ply by ply, over the human games.

    TETRARCH_DIR=/path/to/Tetrarch-main python tools/tetrarch_rules_check.py [N games]

Stops a game at its first walking king (Tetrarch has none) or first difference.
"""
import sys, glob, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T=os.environ["TETRARCH_DIR"]
sys.path.insert(0, T)
from foursight import match as M
from foursight.replay import replay
from tetrarch.board import start_board, MODE_FFA, move_str
from tetrarch import game as G, movegen as gen

def ours(m):
    k = M.move_key(m)
    return k[0] + k[1]


def theirs_str(m):
    return move_str(m).rstrip("abcdefghijklmnpqrt")      # no promotion letter
files=sorted(glob.glob("data/games/game_*.txt"))[:int(sys.argv[1]) if len(sys.argv) > 1 else None]
tot=bad=0
for f in files:
    text=open(f).read()
    board=start_board("modern", MODE_FFA)
    orig=M.Match.play; st={"ply":0,"stop":False,"diff":None}
    def play(self,move):
        if not st["stop"] and not self.walking and not st["diff"]:
            G.resolve(board)
            mine={ours(m) for m in self.legal_moves()}
            theirs={theirs_str(m) for m in gen.gen_legal(board)}
            if mine!=theirs:
                st["diff"]=(self.ply, sorted(mine-theirs)[:4], sorted(theirs-mine)[:4]); 
            else:
                key=ours(move)
                ms=[m for m in gen.gen_legal(board) if theirs_str(m)==key]
                if not ms: st["diff"]=(self.ply,"played move not in theirs",key)
                else: board.make(ms[0])
            st["ply"]+=1
        return orig(self,move)
    M.Match.play=play
    try: replay(text)
    except Exception as e: pass
    M.Match.play=orig
    tot+=1
    print(os.path.basename(f), "plies compared", st["ply"], "DIFF" if st["diff"] else "ok", st["diff"] or "")
    bad+= bool(st["diff"])
print(tot,"games",bad,"with a difference")
