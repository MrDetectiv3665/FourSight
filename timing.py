import signal, sys, time
sys.path.insert(0, "fs")
import foursight.search as S
from foursight.game import Game
from foursight.zobrist import compute_hash
from foursight.searchstats import SearchStats

class Timeout(Exception): pass
def on_alarm(*_): raise Timeout()
signal.signal(signal.SIGALRM, on_alarm)

def fresh():
    g = Game(); g.board.load_starting_position(); g.board.hash = compute_hash(g)
    return g

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 90

print("search(game, depth) from the start position, real evaluator")
print(f"{'plies':>5} {'seconds':>9} {'nodes':>9} {'evals':>9} {'tt_hits':>8} {'ms/node':>8}")
for depth in range(0, 5):
    g = fresh()
    signal.alarm(BUDGET)
    t = time.perf_counter()
    try:
        S.search(g, depth)
    except Timeout:
        print(f"{depth:>5}   timed out after {BUDGET}s (nodes so far {g.search_stats.nodes:,})")
        break
    finally:
        signal.alarm(0)
    dt = time.perf_counter() - t
    st = g.search_stats
    print(f"{depth:>5} {dt:9.2f} {st.nodes:9,} {st.evaluations:9,} {st.tt_hits:8,} {dt/st.nodes*1000:8.2f}")