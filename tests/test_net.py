"""The network inputs and the network search, checked with small untrained networks."""
import random
import time

import numpy as np
import pytest

from chuying.fast_go import FastBoard
from chuying.net import Evaluator, PolicyValueNet, board_planes, liberty_counts, planes_from_arrays, save_net
from chuying.puct import PUCTSearch
from train import symmetry_permutations

NEVER = float("inf")


@pytest.fixture(scope="module")
def evaluator(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("net") / "untrained.pt")
    save_net(PolicyValueNet(16, 1), path)
    return Evaluator(path)


def random_position(rng: random.Random) -> FastBoard:
    board = FastBoard(9)
    for _ in range(rng.randrange(0, 80)):
        moves = board.legal_moves()
        if not moves:
            break
        board.play(rng.choice(moves))
    return board


def walls() -> FastBoard:
    """Black wall on column 4, White wall on column 5: Black 36 points, White 27 + 5.5."""
    board = FastBoard(9)
    for r in range(9):
        board.play(r * 9 + 4)
        board.play(r * 9 + 5)
    return board


def test_same_planes_in_play_and_training():
    """One FastBoard (play) and stored arrays (training) must give the same network input,
    and every board symmetry must turn the planes like the board."""
    rng = random.Random(0)
    perms = symmetry_permutations()
    assert len({tuple(p) for p in perms}) == 8
    for _ in range(200):
        board = random_position(rng)
        x = board_planes(board).reshape(13, 81)
        me = board.stone_to_play()
        y = planes_from_arrays(np.array([board.board]), liberty_counts(board)[None], [board.to_play],
                               [-1 if board.ko is None else board.ko], [board.passes],
                               [board.captured[3 - me] - board.captured[me]]).reshape(13, 81)
        assert np.array_equal(x, y)
        for perm in perms:
            turned = board.copy()
            turned.board = [board.board[p] for p in perm]
            if board.ko is not None:
                turned.ko = int(np.nonzero(perm == board.ko)[0][0])
            assert np.array_equal(board_planes(turned).reshape(13, 81), x[:, perm])


@pytest.mark.parametrize("batch_size", [1, 8])
def test_finished_games_are_exact(evaluator, batch_size):
    """Whatever the network thinks, the search knows who wins once both sides pass."""
    search = PUCTSearch(evaluator, seed=0, batch_size=batch_size)
    board = walls()
    board.play(board.pass_move)                       # Black passes; White is behind
    root = search.search(board, NEVER, max_iterations=600)
    children = {c.move: c for c in root.children}
    assert children[board.pass_move].value_sum == -children[board.pass_move].visits
    assert max(root.children, key=lambda c: c.visits).move != board.pass_move

    board = walls()
    board.play(0)                                     # Black, inside its own area
    board.play(board.pass_move)                       # White passes; Black is ahead
    root = search.search(board, NEVER, max_iterations=600)
    assert max(root.children, key=lambda c: c.visits).move == board.pass_move


def test_batched_evaluation_equals_single(evaluator):
    rng = random.Random(1)
    boards = [random_position(rng) for _ in range(16)]
    probs, values = evaluator.evaluate_batch(boards)
    for i, board in enumerate(boards):
        p, v = evaluator.evaluate(board)
        assert np.allclose(p, probs[i], atol=1e-5) and abs(v - values[i]) < 1e-5


@pytest.mark.parametrize("batch_size", [2, 8])
@pytest.mark.parametrize("reply_check", [0, 4])
def test_virtual_loss_is_removed(evaluator, batch_size, reply_check):
    """After a batched search the visit counts of the tree must add up again."""
    def check(node) -> None:
        if node.expanded and node.children:
            assert node.visits == 1 + sum(c.visits for c in node.children)
        assert abs(node.value_sum) <= node.visits + 1e-9
        for child in node.children:
            check(child)

    rng = random.Random(2)
    for _ in range(8):
        board = random_position(rng)
        if board.is_terminal():
            continue
        search = PUCTSearch(evaluator, seed=0, batch_size=batch_size, fill_eyes=reply_check > 0,
                            reply_check=reply_check)
        root = search.search(board, NEVER, max_iterations=200)
        assert root.visits == 201
        check(root)


def test_search_stops_at_the_deadline(evaluator):
    search = PUCTSearch(evaluator, seed=0, batch_size=8)
    start = time.perf_counter()
    search.search(FastBoard(9), start + 0.2)
    assert time.perf_counter() - start < 1.0
