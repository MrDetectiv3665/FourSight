"""`undo` at the human prompt takes the game back, even to a line far up."""
from foursight.arena import play_game
from foursight.human import HumanPlayer
from foursight.pieces import Color


def _players(script, boards):
    """Four human players reading one shared script of typed lines."""
    lines = iter(script)

    def read(prompt):
        text = next(lines)
        boards.append(text)
        return text

    return {c: HumanPlayer(read=read, write=lambda *a, **k: None, clear=False)
            for c in (Color.RED, Color.BLUE, Color.YELLOW, Color.GREEN)}


OPENING = ["d2-d4", "b5-d5", "e13-e11", "m10-k10",     # round 1 (R B Y G)
           "e2-e4", "b9-d9", "d13-d11", "m9-k9"]       # round 2


def test_undo_to_a_line_and_colour_replays_the_rest():
    taken = []
    # four rounds' worth, then back to just after Blue's move of line 1
    script = OPENING + ["undo 1b", "y", "e13-e11", "m10-k10", "resign",
                        "resign", "resign", "resign", "resign", "resign"]
    players = _players(script, taken)
    outcome = play_game(players, None, max_plies=20)
    notation = [t for _c, t in outcome.match.notation]
    # Red d2-d4, Blue b5-d5, then the replayed Yellow/Green moves
    assert notation[:4] == ["d2-d4", "b5-d5", "e13-e11", "m10-k10"]


def test_undo_one_move_and_a_refusal_for_a_missing_line():
    taken = []
    script = ["d2-d4", "b5-d5", "undo", "y", "undo 9r", "undo 1y", "y",
              "b5-d5", "resign", "resign", "resign", "resign", "resign"]
    players = _players(script, taken)
    outcome = play_game(players, None, max_plies=20)
    notation = [t for _c, t in outcome.match.notation]
    assert notation[:2] == ["d2-d4", "b5-d5"]


def test_undo_target_counts_plies_after_a_player_has_left():
    """In melee_yellow_2 Red and Green are mated: their place in the list
    ("R #") is an entry, not a ply, so a line number must still map to the
    right ply."""
    from foursight.human import COLOR_LETTER
    from tools.blunder_suite import position

    with open("tests/data/melee_yellow_2.txt") as f:
        match = position(f.read(), 399)

    assert len(match.notation) != match.ply         # the "#" entries
    human = HumanPlayer(read=lambda prompt: "y", write=lambda *a, **k: None,
                        clear=False)
    first_hash = next(i for i, (_c, t) in enumerate(match.notation)
                      if t.startswith("#"))
    line = first_hash // 4 + 1                      # the line holding it
    chunk = match.notation[(line - 1) * 4:line * 4]
    index = max(i for i, (_c, t) in enumerate(chunk) if not t.startswith("#"))
    color = chunk[index][0]
    entry = (line - 1) * 4 + index
    plies_before = sum(1 for _c, t in match.notation[:entry + 1]
                       if not t.startswith("#"))
    assert human._undo_target(match, f"{line}{COLOR_LETTER[color]}") == plies_before
    assert human._undo_target(match, "3") == match.ply - 3
