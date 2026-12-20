import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "split_pgn_dump", Path(__file__).resolve().parent.parent / "tools" / "split_pgn_dump.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FEN = '[FEN "x - 0 1 - 5b prm/p8d mpt/20"]\n'
DUMP = ('=====GAME 11111=====\n[Site "https://www.chess.com/variants/game/11111"]\n' + FEN + '1. a\n\n'
        '=====GAME 22222=====\n[Site "https://www.chess.com/variants/game/22222"]\n' + FEN + '1. b\n')


def test_split_keeps_each_game_whole():
    games = mod.split_dump(DUMP)
    assert [g for g, _ in games] == ["11111", "22222"]
    assert games[0][1].startswith('[Site "https://www.chess.com/variants/game/11111"]')
    assert "game/22222" not in games[0][1]


def test_known_ids_are_skipped(tmp_path):
    dump = tmp_path / "d.txt"
    dump.write_text(DUMP, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "game_11111.txt").write_text('[Site "https://www.chess.com/variants/game/11111"]', encoding="utf-8")
    mod.main([str(dump), "--out", str(out)])
    assert (out / "game_22222.txt").exists()
    assert "1. a" not in (out / "game_11111.txt").read_text()


def test_other_promotion_rules_go_to_their_own_folder(tmp_path):
    dump = tmp_path / "d.txt"
    dump.write_text('=====GAME 33333=====\n[Site "https://www.chess.com/variants/game/33333"]\n'
                    '[FEN "x - 0 1 - 5b mpt/20"]\n1. c\n', encoding="utf-8")
    out = tmp_path / "games_new"
    mod.main([str(dump), "--out", str(out)])
    assert not (out / "game_33333.txt").exists()
    assert (tmp_path / "games_other_rules" / "game_33333.txt").exists()