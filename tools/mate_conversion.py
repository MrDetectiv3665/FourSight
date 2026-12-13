import sys,time
S='/tmp/claude-0/-home-claude/7f18b65b-6654-5205-94c5-d949e9975573/scratchpad/fs2'
sys.path.insert(0,S); sys.path.insert(0,S+'/tools')
from blunder_suite import position
from foursight.arena import play_game
from foursight.botspecs import make_factory
from foursight.pieces import Color
from foursight import match as MM
_el=MM.Match._eliminate
LOG=[]
def _e(self,color,reason):
    LOG.append((len(self.game.history),self.turn.name,color.name,str(reason)))
    return _el(self,color,reason)
MM.Match._eliminate=_e
MM.Match.can_claim_win=lambda self,*a,**k: False
MM.Match.worth_claiming=lambda self,*a,**k: False
spec=sys.argv[1]; other=sys.argv[2]; plies=int(sys.argv[3])
text=open(S+'/tests/data/melee_yellow_2.txt').read()
m=position(text,281)
print('start: turn',m.turn.name,'points',{c.name:int(v) for c,v in m.points.items()},'active',[c.name for c in m.game.active_players])
players={c:make_factory(other)(i) for i,c in enumerate(m.game.active_players)}
players[Color.BLUE]=make_factory(spec)(1)
t=time.perf_counter()
out=play_game(players,None,max_plies=281+plies,game=m.game,points=dict(m.points),ply=281,notation=list(m.notation),walking_king_random=True)
print('result',out.reason if hasattr(out,'reason') else '', 'plies',getattr(out,'plies',None),round(time.perf_counter()-t),'s')
mt=out.match if hasattr(out,'match') else None
print({k:v for k,v in vars(out).items() if k in ('points','places','reason','final_points','ply','plies','eliminated')})
if mt is not None: print('alive',[c.name for c in mt.game.active_players],'points',{c.name:int(v) for c,v in mt.points.items()})

print([a for a in dir(out) if not a.startswith('_')])
pg=out.pgn(game_id=1)
import re
print([l for l in pg.splitlines() if l.startswith('[') and any(k in l for k in ('Result','Termination','Points','Place','Reason'))])
rounds=[l for l in pg.splitlines() if re.match(r'\d+\. ',l)]
for l in rounds:
    n=int(l.split('.')[0])
    if n>=71 and ('#' in l or '++' in l and False): print(l)
print(rounds[-3:])

print('ELIMINATIONS (ply, mover, victim, reason):')
for x in LOG:
    if x[0]>=281: print('  ',x)
print('final points',{c.name:int(v) for c,v in out.match.points.items()},'result tag',[l for l in out.pgn(game_id=1).splitlines() if 'Termination' in l])

from collections import Counter
g=out.match.game
for c in g.active_players:
    print(c.name,'pieces',dict(Counter(p.type.name for p in g.board._pieces.values() if p.color is c and not p.zombie)))
print(g.board)
