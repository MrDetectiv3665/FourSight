import importlib.util
import os


def load():
    path = os.path.join(os.path.dirname(__file__), "..", "tools",
                        "engine_ab.py")
    spec = importlib.util.spec_from_file_location("engine_ab", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_two_players_per_side_even_when_both_specs_are_the_same():
    ab = load()

    for game_no in range(4):
        side = ab.side_of_seats(game_no)
        assert side.count(0) == 2 and side.count(1) == 2
        assert side[0] != side[1]               # sides alternate round the table

    assert ab.side_of_seats(0) != ab.side_of_seats(1)   # swapped each game
