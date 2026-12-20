"""
Warm up PyPy's JIT before the first real move.

RESULT (2026-11-21, `pypy3.exe tools\\jit_check.py 30 2 60`): it does not
help. After 60 s (77 searches) of warm-up the first searches still ran at
about 1,000 to 2,000 nodes per second, the same as a cold start, and speed
kept creeping up over the next 30 searches to about CPython's 3,500. The
slow start is not (only) compilation that a warm-up can finish early, so
no tool uses it unless asked (--warmup N); default_seconds() is 0. Kept
for experiments.

PyPy compiles the hot parts of the search while it runs, so a freshly
started bot searches several times slower than one that has been thinking for
a minute (measured: about 500 nodes per second on the first search, 4,500 to
8,000 after 60 searches, against a steady 3,000 on CPython on the same
machine). Call warm_up() once, before the game's clock starts (while the
bot waits for the game to begin), so the first moves do not run on the slow
interpreter.

    from foursight.warmup import warm_up
    warm_up(60, "placement:auto")        # about a minute of dummy searches

or from the command line:

    pypy3.exe -m foursight.warmup 60

It searches positions from a recorded game (opening to endgame) with a bot
of its own, built from the same spec as the live one so the same code gets
compiled; the live bot's state (table, clock bank) is not touched. Under
CPython it does nothing unless `force=True`, since CPython does not warm up.
"""

import os
import platform
import sys
import time

from foursight.botspecs import make_factory
from foursight.replay import replay

# the first 100 rounds of a real game (chess.com 113102546, 10+0)
GAME = """\
1. h2-h3 .. b7-c7 .. i13-i12 .. m11-k11
2. Qg1-j4 .. b9-d9 .. Qh14-i13 .. m8-l8
3. Ne1-f3 .. Qa8-d5 .. h13-h11 .. Nn10-l9
4. Nj1-i3 .. b4-d4 .. d13-d11 .. m4-k4
5. e2-e4 .. Qd5-e6 .. Ne14-f12 .. m6-l6
6. k2-k3 .. Na5-c6 .. Bi14xd9 .. m5-k5
7. Qj4-f8 .. b8-c8 .. Qi13xc7+ .. Bn9xh3
8. Qf8-d10+ .. Ka7-a8 .. Qc7-a7+ .. Bh3xi2+
9. Kh1-g1 .. Nc6xQa7 .. Bd9xc8 .. k4-j4
10. Qd10xNf12 .. Qe6xBc8 .. e13xQf12 .. j4xNi3
11. d2-d3 .. Qc8-i14+# .. k11-j11
12. Bi1xBa9 .. Ka8xBa9 .. Nl9-k7
13. Bf1-e2 .. Na10-c9 .. j11xi12
14. Kg1-f1 .. Na7-c6 .. i12xh11
15. Kf1-e1 .. b5-c5 .. h11-g11=D
16. g2-g3 .. Qi14-b7 .. Rn11-l11
17. j2xi3 .. Ba6-b5 .. Rl11-l10
18. Nf3-h4 .. Nc9-e10 .. Qg11-i9+
19. Rk1-i1 .. Ne10-c9 .. Bi2-m6
20. Ke1-d2 .. Ra4-a8 .. Qn7-m8
21. Rd1-g1 .. Ra11-a10 .. Rn4-i4
22. Kd2-e1 .. Ka9-b8 .. Ri4-i8+
23. Nh4-f3 .. Kb8-a7 .. Ri8xRa8+
24. g3-g4 .. Nc9xRa8 .. Bm6-k8
25. g4-g5 .. b10-d10 .. Qm8-l9
26. Rg1-g3 .. Ka7-a6 .. Qi9-b9
27. g5-g6 .. Nc6-b8 .. Rl10-g10
28. g6-g7 .. Bb5xRg10 .. Qb9xRa10
29. g7-g8=D .. Nb8xQa10 .. m7-l7
30. Qg8xBg10 .. Ka6-a5 .. Nn5-m7
31. Qg10-m4 .. Na10-c9 .. Ql9-n7
32. Qm4-h4 .. d10-e10 .. Bn6xk3
33. Ri1-g1 .. Nc9xd11 .. k5-j5
34. i3-i4 .. Nd11-c9 .. j5-i5
35. Qh4-g5 .. b11-d11 .. Bk3-j4
36. Qg5-f4 .. d11-e11 .. Nm7-k6
37. Qf4-g5 .. e11-f11 .. Qn7-k10
38. Qg5-f4 .. Ka5-b4 .. m10-l10
39. Rg1-f1 .. Na8-c7 .. Kn8-m8
40. Qf4-g5 .. Qb7-b10 .. Qk10-f10
41. Rf1-j1 .. Nc7-e8 .. Qf10-j6
42. Rj1-f1 .. e10-f10 .. Qj6-h8
43. Qg5-d5 .. Kb4-a5 .. l10-k10
44. Qd5-f7 .. Ne8-c7 .. Qh8-c8
45. Rg3-g5 .. f10-g10 .. Nk7-j9
46. Rg5-g1 .. f11-g11 .. Nk6-j8
47. Rg1-g5 .. g11-h11=D .. l7-k7
48. Nf3xd4 .. Qh11-a11 .. Bk8-l7
49. Qf7-g6 .. Qa11-a10 .. Qc8-d8
50. Nd4-f3 .. Qa10-h3 .. m9-l9
51. Rf1-g1 .. Nc7-e6 .. Qd8-c8
52. Qg6xNe6 .. Qh3xQe6 .. Qc8xQe6
53. Rg5xg10 .. Qb10xRg10 .. l6-k6
54. Rg1-g5 .. Qg10-d7 .. Qe6-e11
55. Rg5-g3 .. Qd7-b9 .. Qe11-a11+
56. e4-e5 .. Ka5-b5 .. Nj9-i7
57. Rg3-g5 .. Nc9-e10 .. Bl7-h11+
58. e5-e6 .. b6-c6 .. Nj8-i6
59. Rg5-e5 .. Ne10-g9 .. Bh11-j9
60. e6-e7 .. Ng9-e10 .. Ni7-g6
61. e7-e8=D .. Ne10-d12 .. Ng6xRe5
62. Qe8xNe5 .. Nd12-c10 .. Qa11-f11
63. Qe5-i1 .. Nc10-d8 .. Bj4-m7
64. Ke1-d1 .. Nd8-c10 .. Qf11-d11
65. Nf3-e1 .. Qb9-b10 .. Km8-m9
66. Qi1-k3 .. Nc10-e9 .. Qd11-h7
67. Qk3xk6 .. Ne9-d7 .. Ni6-j8
68. Qk6-m4 .. Qb10-j10 .. Km9-m8
69. Qm4-m5 .. Qj10-k11 .. Qh7xNd7
70. Qm5xi5 .. c6xQd7 .. Bj9-l7
71. Qi5-d5 .. Qk11-d4 .. l8-k8
72. Qd5-f7 .. Kb5-b6 .. Bm7-l8
73. i4-i5 .. Qd4-d6 .. k7-j7
74. Qf7-i7 .. Qd6-f6 .. Bl8-k7
75. f2-f3 .. d7-e7 .. Km8-l8
76. Qi7-k5 .. e7-f7 .. Kl8-m8
77. Qk5-k3 .. f7-g7 .. Nj8-i6
78. Qk3-g3 .. g7-h7=D .. Ni6-j8
79. Qg3-b8+ .. Qh7-b7 .. Nj8-i6
80. Qb8-e11 .. Qf6-k1 .. Bk7xi5
81. Qe11-e9+ .. Qb7-c7 .. Bi5-h4
82. Qe9-b9+ .. Qc7-b7 .. Bh4xQk1
83. Qb9-g4 .. Qb7-c6 .. Bk1-d8+
84. Qg4-g8 .. Kb6-b5 .. Bd8-h12
85. Qg8-g1 .. c5-d5 .. Bh12-m7
86. Qg1-j1 .. Kb5-c5 .. k10-j10
87. Qj1-a10 .. Qc6-e6 .. Ni6-j8
88. Qa10-c10+ .. Qe6-c6 .. j10-i10
89. Qc10-h5 .. Qc6-e6 .. l9-k9
90. Qh5-m5 .. d5-e5 .. i10-h10
91. Qm5-g5 .. Kc5-d6 .. Nj8-i6
92. Qg5-m5 .. Qe6-f6 .. Ni6-j8
93. Qm5-i1 .. Qf6-e6 .. h10-g10=D
94. Be2-f1 .. Kd6-d5 .. Qg10-d10+
95. Bf1xBl7+ .. Kd5-c6 .. Nj8xBl7
96. Qi1-i4 .. e5-f5 .. Qd10-g7
97. Qi4-f1 .. Qe6-d5 .. Qg7-g5
98. Qf1-f2 .. Kc6-b5 .. Bm7-l8
99. Qf2-e2 .. Kb5-c6 .. Bl8xNe1
100. Kd1xBe1 .. Kc6-d6 .. Qg5-h5
"""


class _Done(Exception):
    pass


def warm_up(seconds=60.0, spec="placement:auto", per_search=1.0,
            force=False, log=print):
    """Search recorded positions for about `seconds` seconds. Returns the
    number of searches made (0 under CPython unless `force`)."""
    if platform.python_implementation() != "PyPy" and not force:
        return 0

    started = time.perf_counter()
    bot = make_factory(f"{spec}:mt{per_search}")(1)
    searches = [0]

    def on_entry(number, entry, match):
        if time.perf_counter() - started >= seconds:
            raise _Done

        # every third position, once the opening is over
        if (match.ply < 8 or match.ply % 3 or match.over
                or match.turn not in match.game.active_players
                or match.turn in match.walking):
            return

        bot.choose(match, None)
        searches[0] += 1

    while time.perf_counter() - started < seconds:
        try:
            replay(GAME, on_entry=on_entry)
        except _Done:
            break

        bot = make_factory(f"{spec}:mt{per_search}")(1)      # a new pass

    if log:
        log(f"warm-up: {searches[0]} searches in "
            f"{time.perf_counter() - started:.0f}s")

    return searches[0]


def default_seconds():
    """The warm-up a tool uses unless told otherwise: none (it was measured
    to make no difference, see the module docstring)."""
    return 0.0


def warm_up_specs(specs, seconds):
    """Warm up for each timed spec in turn (the seconds shared between them)."""
    timed = list(dict.fromkeys(s for s in specs if ":auto" in s))

    if seconds and timed:
        for spec in timed:
            warm_up(seconds / len(timed), spec)


def worker_init(seconds, specs):
    """Pool initializer: every worker process warms up once, at its start."""
    warm_up_specs(specs, seconds)


def worker_init_from_env():
    """Initializer for the arena's workers: FOURSIGHT_WARMUP seconds, set by
    tools/arena.py --warmup."""
    warm_up_specs(["placement:auto"],
                  float(os.environ.get("FOURSIGHT_WARMUP", "0") or 0))


if __name__ == "__main__":
    warm_up(float(sys.argv[1]) if len(sys.argv) > 1 else 60.0,
            sys.argv[2] if len(sys.argv) > 2 else "placement:auto",
            force=True)
