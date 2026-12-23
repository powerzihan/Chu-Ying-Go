"""The fast board against reference games from the tournament engine (PyGo).

tests/data/reference_*.json.gz hold random games played on that engine, with the complete
state after every move: board, player to move, ko point, passes, captured stones and legal
moves. The fast board replays each game and must agree with every one of them, and with the
final scores. (12 games on 9x9 and 30 on 5x5, where captures and ko are frequent. During
development the two were also compared directly over 50 games on 9x9, 34,629 moves.)
"""
import gzip
import json
import os

import pytest

from chuying.fast_go import EMPTY, FastBoard, parse_point, point_name

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def state(board: FastBoard):
    return ["".join(map(str, board.board)), board.to_play, -1 if board.ko is None else board.ko,
            board.passes, board.captured[1:]]


@pytest.mark.parametrize("size", [5, 9])
def test_same_as_reference_engine(size):
    with gzip.open(os.path.join(DATA, f"reference_{size}x{size}.json.gz"), "rt") as f:
        games = json.load(f)
    for game_no, game in enumerate(games):
        board = FastBoard(game["size"], game["komi"])
        for ply, (*expected, legal_mask) in enumerate(game["positions"]):
            where = f"{size}x{size} game {game_no}, position {ply}"
            assert state(board) == expected, where
            legal = {p for p in range(size * size + 1) if int(legal_mask, 16) >> p & 1}
            assert set(board.legal_moves()) == legal, where
            check_try_play(board, legal, where)
            if ply < len(game["moves"]):
                board.play(game["moves"][ply])
        assert board.is_terminal()
        assert list(board.scores()) == game["scores"]
        assert board.black_wins() == game["black_wins"]


def check_try_play(board: FastBoard, legal: set, where: str) -> None:
    """try_play (used by playouts) accepts exactly the legal points and plays them like play."""
    for p in range(board.pass_move):
        if board.board[p] != EMPTY:
            continue
        tried, expected = board.copy(), board.copy()
        assert tried.try_play(p) == (p in legal), where
        if p in legal:
            expected.play(p)
        assert state(tried) == state(expected), where


def test_illegal_moves_are_refused():
    board = FastBoard(9)
    board.play(40)
    with pytest.raises(ValueError):
        board.play(40)


def test_coordinates():
    assert point_name(0) == "A9" and point_name(80) == "J1" and point_name(81) == "pass"
    assert all(parse_point(point_name(m)) == m for m in range(82))
    assert parse_point("I5") is None and parse_point("A0") is None and parse_point("K1") is None
