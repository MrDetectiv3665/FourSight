"""
How fast is the search? Fixed-depth searches of the same positions, timed,
with the chosen moves printed so a change that alters play shows up.

    py tools/speed_bench.py                       base and ev2, depth 2 and 3
    py tools/speed_bench.py --specs placement:2:2,placement:3:2:ev2 --repeat 3

Positions are prefixes of a recorded game (--game FILE, default: the
built-in one), after move 4, 6, 8, 10 and 12 (before red's king walks).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight.botspecs import make_factory  # noqa: E402
from foursight.replay import replay  # noqa: E402

GAME = """\
1. Ne1-f3 .. b9-d9 .. Ne14-f12 .. Nn10-l11
2. e2-e4 .. Qa8xf13+ .. Kg14xQf13 .. Nn5-l4
3. Bf1xb5 .. Ba6xBb5 .. Kf13-g12 .. m6-k6
4. Qg1-f1 .. Bb5xQf1 .. Qh14-g14 .. m7-k7
5. Nf3-h4 .. Bf1xg2+ .. Qg14-d11 .. Bn6-l8
6. Kh1-g1 .. Bg2xk6 .. Qd11xd9 .. Nl4xBk6
7. Nh4-i6 .. Na10-c9 .. Qd9-h5 .. m5-l5
8. Ni6-g7 .. Nc9-e10 .. Qh5-d9 .. m4-k4
9. i2-i4 .. Ne10xNf12 .. Qd9-j9 .. m9-k9
10. Kg1-f1 .. Nf12xh13 .. Qj9-j12+ .. m10-l10
11. Kf1-g2 .. Nh13xQj12 .. i13xNj12 .. Bn9-m10
12. Rd1-f1 .. b7-d7 .. Bi14-h13 .. Kn8-m9
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs",
                    default="placement:2:2,placement:2:2:ev2,"
                            "placement:3:2,placement:3:2:ev2")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--game", default=None)
    args = ap.parse_args()
    text = open(args.game).read() if args.game else GAME
    lines = text.strip().split("\n")
    plies = [4, 6, 8, 10, 12]                  # lines (4 plies each)
    positions = [replay("\n".join(lines[:n])) for n in plies
                 if n <= len(lines)]

    for spec in args.specs.split(","):
        total, picks = 0.0, []

        for match in positions:
            for _ in range(args.repeat):
                bot = make_factory(spec)(1)
                started = time.perf_counter()
                move = bot.choose(match, None).action
                total += time.perf_counter() - started

            picks.append(f"{move.from_square}{move.to_square}")

        print(f"{spec:34s} {total / args.repeat:6.2f}s  {' '.join(picks)}")


if __name__ == "__main__":
    main()
