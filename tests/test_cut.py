import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import tactic_suite as t  # noqa: E402
from foursight.botspecs import make_factory  # noqa: E402
from foursight.replay import entries  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def root_scores(path, count, cut, depth):
    text = open(os.path.join(ROOT, path), encoding="utf-8").read()
    ents = entries("\n".join(l for l in text.splitlines() if l[:1].isdigit()))
    match = t.prefix(ents, count)
    bot = make_factory("placement:auto:mt1")(1)
    bot._prepare(match)
    match.game.cut_enabled = cut
    moves = sorted(match.legal_moves(),
                   key=lambda m: (m.from_square, m.to_square, str(m.promotion)))
    scores = bot._root_scores(match.game, moves, depth)
    scores = list(scores.values()) if isinstance(scores, dict) else list(scores)

    return scores, match.game.search_stats.nodes, len(match.game.active_players)


def test_two_player_cutoffs_change_no_root_score_and_save_nodes():
    path, count = "data/games/game_93170298.txt", 162      # two players left
    plain, nodes_plain, players = root_scores(path, count, False, 3)
    cut, nodes_cut, _ = root_scores(path, count, True, 3)

    assert players == 2
    assert plain == cut
    assert nodes_cut < nodes_plain


def test_cutoffs_are_inert_with_three_or_more_players():
    path, count = "data/games/game_101044784.txt", 210     # three players
    plain, nodes_plain, players = root_scores(path, count, False, 2)
    cut, nodes_cut, _ = root_scores(path, count, True, 2)

    assert players >= 3
    assert plain == cut and nodes_cut == nodes_plain
