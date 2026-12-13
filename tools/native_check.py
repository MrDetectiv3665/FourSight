"""
Does the native core (foursight/native.py, native/) agree with the Python
rules?  Replays real games (data/games) and, at every position:

  * the legal moves of every colour still in the game (and of every
    walking colour) are the same set in both implementations;
  * every PERFT_EVERY positions, the legal-move tree to depth 2 has the same
    leaf count and the same sum of leaf hashes.

    py tools/native_check.py                    # all games
    py tools/native_check.py --games 20 --bench

--bench times perft(3) from 20 positions in Python and in the library.
Needs the library: cd native && cargo build --release
"""

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foursight import native  # noqa: E402
from foursight.match import Match  # noqa: E402
from foursight.replay import entries, parse_move  # noqa: E402
from foursight.rules import generate_all_legal_moves  # noqa: E402

MASK = (1 << 64) - 1


def python_legal(game, color):
    return {
        (m.from_square, m.to_square, m.promotion is not None, m.is_castle,
         m.is_en_passant)
        for m in generate_all_legal_moves(game, color)
    }


def python_perft(game, depth, acc):
    if depth == 0:
        acc[0] = (acc[0] + game.board.hash) & MASK
        return 1

    nodes = 0

    for move in generate_all_legal_moves(game, game.turn):
        game.make_move(move)
        game.next_turn()
        nodes += python_perft(game, depth - 1, acc)
        game.undo_move()

    return nodes


def replay(path):
    """Yield (ply, match) at every position of the game, one match object
    advanced move by move."""
    text = open(path, encoding="utf8").read()
    all_entries = entries("\n".join(
        l for l in text.splitlines() if l[:1].isdigit()))
    match = Match(walking_king_random=False)

    yield 0, match

    for ply, entry in enumerate(all_entries, 1):
        who = match.turn

        if entry in ("R", "S", "#"):
            if entry == "R":
                match.resign(who)
            continue

        flagged = entry.endswith("T")
        resigned = entry.endswith("R") and len(entry) > 1
        token = entry[:-1] if flagged or resigned else entry

        if flagged:
            match.flag(who)

        if not token:
            continue

        match.play(parse_move(match, token))

        if resigned and not match.over:
            match.resign(who)

        yield ply, match

        if match.over:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--perft-every", type=int, default=12)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    if not native.available():
        sys.exit("library not built: cd native && cargo build --release")

    files = sorted(glob.glob("data/games/game_*.txt"))

    if args.games:
        files = files[:args.games]

    positions = compared = perfts = bad = 0
    keep = []

    for path in files:
        for ply, match in replay(path):
            game = match.game
            positions += 1
            colors = set(game.active_players) | set(game.walking)

            for color in colors:
                want = python_legal(game, color)
                got, _ = native.legal_moves(game, color)
                compared += 1

                if want != got:
                    bad += 1

                    if bad <= 5:
                        print("LEGAL MISMATCH", path, ply, color.name,
                              "python only:", sorted(want - got)[:4],
                              "native only:", sorted(got - want)[:4])

            if ply % args.perft_every == 0 and match.turn in game.active_players:
                acc = [0]
                want_n = python_perft(game, 2, acc)
                got_n, got_sum = native.perft(game, 2)
                perfts += 1

                if (want_n, acc[0]) != (got_n, got_sum):
                    bad += 1

                    if bad <= 5:
                        print("PERFT MISMATCH", path, ply, want_n, got_n,
                              acc[0] == got_sum)

                if len(keep) < 20 and ply > 60 and ply % 24 == 0:
                    keep.append((path, ply))

    print(f"{len(files)} games, {positions} positions, {compared} legal-move "
          f"comparisons, {perfts} perft(2) comparisons, {bad} mismatches")

    if args.bench and keep:
        py = nat = 0.0
        nodes = 0

        for path, target in keep:
            for ply, match in replay(path):
                if ply == target:
                    game = match.game
                    break

            if game.turn not in game.active_players:
                continue

            t0 = time.perf_counter()
            n_py = python_perft(game, 3, [0])
            py += time.perf_counter() - t0
            t0 = time.perf_counter()
            n_nat, _ = native.perft(game, 3)
            nat += time.perf_counter() - t0
            assert n_py == n_nat, (path, target, n_py, n_nat)
            nodes += n_py

        print(f"perft(3), {len(keep)} positions, {nodes} leaves: python "
              f"{py:.2f}s ({nodes / py:,.0f} leaves/s), native {nat:.3f}s "
              f"({nodes / nat:,.0f} leaves/s), speed-up x{py / nat:.0f}")


if __name__ == "__main__":
    main()
