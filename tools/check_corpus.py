"""Replay every game in data/games (both record formats) and say which fail.

    python tools/check_corpus.py [DIR]
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from foursight.replay import replay  # noqa: E402

folder = sys.argv[1] if len(sys.argv) > 1 else "data/games"
files = sorted(glob.glob(os.path.join(folder, "game_*.*")))
bad = 0

for f in files:
    text = open(f, encoding="utf-8").read()

    try:
        replay(text)
    except Exception as exc:
        bad += 1
        print(f"FAIL {os.path.basename(f)}: {str(exc)[:110]}")

print(f"{len(files) - bad}/{len(files)} replay")
