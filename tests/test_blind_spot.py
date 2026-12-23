"""The self-play blind spot, on the position of a lost tournament game (see the README).

Black (Chu-Ying) played D1, which puts the white stone on E1 in atari. White saved it by
filling its own eye at F1. The network gives F1 a prior of about 4e-6, and before v8 the
search left own-eye fills out of the tree altogether.
"""
import json
import os

import pytest

from chuying.fast_go import FastBoard, point_name
from chuying.mcts import is_own_eye
from chuying.net import Evaluator
from chuying.puct import PUCTSearch
from chuying.versions import VERSIONS

GAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "blind_spot_game.json")


@pytest.fixture(scope="module")
def position():
    with open(GAME) as f:
        moves = json.load(f)["moves"]
    board = FastBoard(9)
    for move in moves[:-2]:
        board.play(move)
    return board, moves[-2], moves[-1]


def search(board, fill_eyes, reply_check):
    puct = PUCTSearch(Evaluator(VERSIONS["v8"]["net_path"]), seed=0, batch_size=8,
                      fill_eyes=fill_eyes, reply_check=reply_check)
    return puct.search(board, float("inf"), max_iterations=1000)


def node(root, *moves):
    for move in moves:
        root = next((c for c in root.children if c.move == move), None)
        if root is None:
            return None
    return root


def test_the_reply_fills_an_own_eye(position):
    board, played, reply = position
    after = board.copy()
    after.play(played)
    assert (point_name(played), point_name(reply)) == ("D1", "F1")
    assert is_own_eye(after, reply, after.stone_to_play()) and after.is_legal(reply)


def test_only_both_changes_together_find_the_reply(position):
    board, played, reply = position
    for reply_check in (0, 4):
        assert node(search(board, False, reply_check), played, reply) is None   # not in the tree
    unseen = node(search(board, True, 0), played, reply)
    assert unseen.visits == 0 and unseen.prior < 1e-4                            # in it, never tried
    both = search(board, True, 4)
    assert node(both, played, reply).visits > 0
    before = node(search(board, False, 0), played)
    after = node(both, played)
    assert after.value_sum / after.visits < before.value_sum / before.visits     # D1 looks worse now
