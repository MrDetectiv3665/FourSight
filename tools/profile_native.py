"""One native search for profiling (run under valgrind --tool=callgrind with
FOURSIGHT_NATIVE_LIB pointing at a build with debug info):

  CARGO_PROFILE_RELEASE_DEBUG=2 cargo build --release --target-dir ../prof_target
  FOURSIGHT_NATIVE_LIB=.../libfoursight_native.so valgrind --tool=callgrind \
      --callgrind-out-file=cg.out python3 tools/profile_native.py PGN IDX --depth 3
  callgrind_annotate cg.out
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from foursight.botspecs import make_factory  # noqa: E402
from foursight.match import move_key  # noqa: E402
from foursight.ordering import order_tiered  # noqa: E402
import search_proxy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pgn")
ap.add_argument("idx", type=int)
ap.add_argument("--depth", type=int, default=3)
args = ap.parse_args()
match = search_proxy.position(args.pgn, args.idx)
game = match.game
bot = make_factory("placement:auto:nobook")(1)
bot._prepare(match)
game.root_color = game.turn
game.root_ply = len(game.history)
moves = sorted(match.legal_moves(), key=move_key)
order_tiered(game, moves)
bot._native_sync(game)
t = time.time()
scores = bot._root_scores(game, moves, args.depth)
print("nodes", game.search_stats.nodes, "seconds %.2f" % (time.time() - t),
      "best %.5f" % max(scores))
