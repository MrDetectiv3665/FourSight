

def test_has_attacker_agrees_with_attackers_of_on_real_positions():
    # a differential test over every square and colour of several positions
    from foursight.pieces import Color
    from foursight.replay import replay
    from foursight.rules import attackers_of, has_attacker

    text = open("data/games/game_112593760.txt").read()
    lines = [l for l in text.split("\n") if l[:1].isdigit()]

    for upto in (4, 12, 24, 40, 56):
        board = replay("\n".join(lines[:upto])).game.board

        for color in Color:
            for name in list(board._occupants):
                assert has_attacker(board, name, color) == bool(
                    attackers_of(board, name, color)
                ), (upto, color, name)
