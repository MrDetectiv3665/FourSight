"""
Is the interpreter fast on the search? Run it under each interpreter:

    pypy3.exe tools\\jit_check.py 60        (60 searches, default 12)
    pypy3.exe tools\\jit_check.py 60 2 60   (... with 60 s of warm-up first)
    python tools\\jit_check.py 60

Prints which interpreter runs, how fast a plain loop is (a PyPy with its
JIT working does it several times faster than CPython), then the same
two-second search on one middlegame position, repeated: if nodes per second
climb over the first runs that is JIT warm-up; if they stay flat and low,
the search itself runs slowly on that interpreter.
"""

import glob
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tactic_suite as t  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.replay import entries  # noqa: E402

print(platform.python_implementation(), sys.version.split()[0], sys.executable)
print("JIT env:", {k: v for k, v in os.environ.items() if "JIT" in k.upper()})

started = time.perf_counter()
total = 0

for i in range(3_000_000):
    total += i % 7

print(f"plain loop (3M iterations): {time.perf_counter() - started:.2f}s")

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
WARM = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

if WARM:
    from foursight.warmup import warm_up

    warm_up(WARM, "placement:auto", force=True)

# five different positions, taken in turn, so the JIT cannot just learn one
games = []

for path in sorted(glob.glob("data/games/game_*.txt"))[3:8]:
    games.append(entries("\n".join(
        l for l in open(path, encoding="utf-8").read().splitlines()
        if l[:1].isdigit())))

print(f"\n{RUNS} searches of up to {SECONDS:g}s, five positions in turn, one bot kept:")
bot = make_factory(f"placement:auto:mt{SECONDS}")(1)

rates = []

for run in range(1, RUNS + 1):
    ents = games[run % len(games)]
    match = t.prefix(ents, 120)

    if match.over or match.turn not in match.game.active_players \
            or match.turn in match.walking:
        match = t.prefix(ents, 121)

    began = time.perf_counter()
    bot.choose(match, None)
    wall = time.perf_counter() - began
    info = bot.last_search or {}
    nodes = info.get("nodes", 0)
    print(f"  run {run:2d}: depth {info.get('depth')}  nodes {nodes:7d}  "
          f"wall {wall:.2f}s  cpu-seconds {info.get('seconds', 0):.2f}  "
          f"nodes/wall-s {nodes / wall:8,.0f}", flush=True)
    rates.append(nodes / wall)

third = max(1, len(rates) // 3)
print(f"\nmedian nodes/s: first third {sorted(rates[:third])[third // 2]:,.0f}   "
      f"last third {sorted(rates[-third:])[third // 2]:,.0f}")
