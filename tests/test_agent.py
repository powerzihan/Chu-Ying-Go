"""The complete agent: legal moves, clock, pass rules, and the versions."""
import os

import pytest

from chuying.agent import LONG_GAME_STONES, ChuYingAgent
from chuying.fast_go import FastBoard
from chuying.versions import VERSIONS
from test_net import walls


def fast(version: str, **changes) -> ChuYingAgent:
    """A version of the agent with very little thinking time."""
    return ChuYingAgent(**{**VERSIONS[version], "move_time": 0.03, "time_manager": False, **changes})


@pytest.mark.parametrize("version", sorted(VERSIONS))
def test_every_version_plays_legal_moves(version):
    agent, board = fast(version), FastBoard(9)
    assert agent.uses_net == ("net_path" in VERSIONS[version])
    for _ in range(12):
        move = agent.get_move(board, 15.0)
        assert board.is_legal(move)
        board.play(move)


def test_tree_is_reused():
    agent, board = fast("v8", move_time=0.3), FastBoard(9)
    for _ in range(3):                     # after our move, answer with the reply it expects
        move = agent.get_move(board)
        ours = next(c for c in agent._tree.children if c.move == move)
        reply = max(ours.children, key=lambda c: c.visits).move
        board.play(move)
        board.play(reply)
        assert agent._kept_subtree(board) is not None


def test_budget_never_touches_the_reserve():
    agent = ChuYingAgent(**VERSIONS["v1"])
    for clock in (60.0, 15.0, 3.0, 1.0, 0.5, 0.3, 0.1):
        budget = agent._budget(FastBoard(9), clock)
        assert 0 <= budget <= max(0.0, clock - agent.reserve) and budget <= agent.max_move_time


def test_passes_to_win_and_never_to_lose():
    agent = fast("v8")
    board = walls()
    board.play(0)
    board.play(board.pass_move)            # White passes while Black is ahead: end the game
    assert agent.get_move(board) == board.pass_move
    agent.reset()
    board = walls()
    board.play(board.pass_move)            # Black passes while White is behind: play on
    assert agent.get_move(board) != board.pass_move


def test_endless_games_are_ended():
    agent, board = fast("v8"), walls()
    board.captured = [0, LONG_GAME_STONES, LONG_GAME_STONES]
    board.play(board.pass_move)            # White is behind, but the game is far too long
    assert agent.get_move(board) == board.pass_move


def test_missing_network_falls_back_to_playouts(capsys):
    agent = ChuYingAgent(move_time=0.05, net_path=os.path.join("no", "such", "file.pt"))
    assert not agent.uses_net and "could not load" in capsys.readouterr().out
    board = FastBoard(9)
    assert board.is_legal(agent.get_move(board))
