"""Does the Tetrarch adapter work on this machine?  One engine start, one move.

    set TETRARCH_DIR and TETRARCH_PYTHON (see foursight/external.py), then
    python tools/tetrarch_probe.py

Prints each step, so a hang shows where it stopped; waits are limited (90 s to
start, a few seconds to move) and an error shows Tetrarch's own stderr.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import Match, move_key  # noqa: E402

print("TETRARCH_DIR   =", os.environ.get("TETRARCH_DIR"))
print("TETRARCH_PYTHON=", os.environ.get("TETRARCH_PYTHON", "python3 (default)"))
p = make_factory("tetrarch:mt500")(1)
m = Match(walking_king_random=False)
t = time.time()
print("starting engine ...", flush=True)

try:
    d = p.choose(m, None)
    legal = {move_key(x) for x in m.legal_moves()}
    print("engine answered in %.1f s with %s; legal in our game: %s; notes: %s"
          % (time.time() - t, move_key(d.action), move_key(d.action) in legal, p.rule_notes))
except Exception as e:
    print("FAILED:", e)
    print("stderr log:", getattr(p, "errlog", None))
finally:
    p.close()
