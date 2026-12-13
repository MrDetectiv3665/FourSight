import sys,json,os,glob
sys.path.insert(0,'.'); sys.path.insert(0,'tools')
import tactic_suite as ts
import option_sensitivity as O
from foursight.replay import entries
from foursight.pgn import move_text
rows=json.load(open(os.path.join('data','tactics','option_sensitivity_2026-11-20.json')))
which=sys.argv[1:] or ["chkext","qevade"]
base=O.make(2); base3=O.make(3)
def find(moves,sq): 
    return [i for i,m in enumerate(moves) if [m.from_square,m.to_square]==sq][0]
for opt in which:
    bot=O.make(2,**O.OPTIONS[opt])
    print(f"\n===== {opt}: {len(rows[opt])} changed positions (fixed depth 2; d3 = baseline at depth 3) =====")
    print("kind | game@ply | mover | baseline move | option move | human move | exposed after (base/opt) | d2 base-eval of (base,opt) | d2 option-eval of (base,opt) | d3 base-eval of (base,opt) -> d3 prefers")
    for r in rows[opt]:
        text=open(f"data/games/{r['game']}",encoding='utf-8').read()
        ents=entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
        m=ts.prefix(ents,r['index']); me=m.turn
        moves=sorted(m.legal_moves(),key=lambda x:tuple(ts.key_of(x)))
        ib=find(moves,r['base']); io=find(moves,r['option'])
        def name(i):
            mm=ts.prefix(ents,r['index']); mv=[x for x in mm.legal_moves() if (x.from_square,x.to_square)==(moves[i].from_square,moves[i].to_square) and x.promotion==moves[i].promotion][0]
            return move_text(mm.game.board,mv,mv.captured_piece)
        human=ents[r['index']].rstrip('T').rstrip('R')
        base._prepare(m); b2=base._root_scores(m.game,moves,2)
        bot._prepare(m); o2=bot._root_scores(m.game,moves,2)
        base3._prepare(m); b3=base3._root_scores(m.game,moves,3)
        pref="BASE" if b3[ib]>b3[io]+1e-9 else ("OPTION" if b3[io]>b3[ib]+1e-9 else "tie")
        hm=" (=baseline)" if human==name(ib) else (" (=option)" if human==name(io) else "")
        print(f"{r['kind']:15s}| {r['game'][5:14]}@{r['index']+1} | {me.name[:3]} | {name(ib):12s} | {name(io):12s} | {human}{hm} | {r['exposed_base']}/{r['exposed_option']} | ({b2[ib]:.2f},{b2[io]:.2f}) | ({o2[ib]:.2f},{o2[io]:.2f}) | ({b3[ib]:.2f},{b3[io]:.2f}) -> {pref}",flush=True)
