"""Policy-value network for 9x9 Go and its input features.

Architecture as in AlphaGo Zero (Silver et al., 2017): a small residual CNN with a
policy head (82 logits: 81 points + pass) and a value head (tanh, the expected
result for the player to move). Following KataGo (Wu, 2019) it also has an
ownership head (tanh per point: +1 = the player to move owns it at the end of the
game), an auxiliary target that speeds up learning and fits PyGo's territory
scoring. KataGo's "game-specific features" idea is used for the inputs: besides the
stones, the network gets liberty counts, the ko point and the captured-stone
difference (which counts in PyGo's score).

Input planes (all from the point of view of the player to move):
    0 own stones, 1 opponent stones, 2 empty points,
    3-5 own stones whose group has 1 / 2 / 3+ liberties,
    6-8 opponent stones whose group has 1 / 2 / 3+ liberties,
    9 ko point (the point the player to move may not play),
    10 constant 1 if the player to move is White (White gets the komi),
    11 constant 1 if the opponent has just passed (passing now ends the game),
    12 constant (opponent's captured stones - own captured stones) / 10
       (each side loses one point per captured stone of its own colour).

The same function, `planes_from_arrays`, builds the inputs during training (a
batch of stored positions) and during play (one FastBoard), so the two cannot
drift apart.
"""
import numpy as np
import torch
import torch.nn as nn

from chuying.fast_go import BLACK, EMPTY, FastBoard

N_PLANES = 13


def liberty_counts(board: FastBoard) -> np.ndarray:
    """For every point: the number of liberties of the group on it (0 if empty)."""
    cells, nbrs = board.board, board.nbrs
    libs = np.zeros(len(cells), dtype=np.int8)
    seen = [False] * len(cells)
    for p, v in enumerate(cells):
        if v == EMPTY or seen[p]:
            continue
        group, liberties = [p], set()
        seen[p] = True
        i = 0
        while i < len(group):
            for q in nbrs[group[i]]:
                c = cells[q]
                if c == EMPTY:
                    liberties.add(q)
                elif c == v and not seen[q]:
                    seen[q] = True
                    group.append(q)
            i += 1
        libs[group] = min(len(liberties), 127)
    return libs


def planes_from_arrays(board, libs, to_play, ko, passes, cap_diff, size: int = 9) -> np.ndarray:
    """Input planes for a batch of positions.

    Args (batch dimension first):
        board: (B, N) int, 0 empty / 1 Black / 2 White.
        libs: (B, N) int, liberty count of the group on each point (0 if empty).
        to_play: (B,) 0 = Black to move, 1 = White to move.
        ko: (B,) ko point index or -1.
        passes: (B,) consecutive passes before this position.
        cap_diff: (B,) opponent's captured stones - own captured stones.
    Returns: (B, N_PLANES, size, size) float32.
    """
    board = np.asarray(board)
    libs = np.asarray(libs)
    to_play = np.asarray(to_play).reshape(-1, 1)
    n_batch, n = board.shape
    own_colour = np.where(to_play == 0, BLACK, 2)
    own = board == own_colour
    opp = (board != 0) & ~own
    x = np.zeros((n_batch, N_PLANES, n), dtype=np.float32)
    x[:, 0] = own
    x[:, 1] = opp
    x[:, 2] = board == 0
    for k, (lo, hi) in enumerate(((1, 1), (2, 2), (3, 127))):
        in_range = (libs >= lo) & (libs <= hi)
        x[:, 3 + k] = own & in_range
        x[:, 6 + k] = opp & in_range
    ko = np.asarray(ko)
    rows = np.nonzero(ko >= 0)[0]
    x[rows, 9, ko[rows]] = 1.0
    x[:, 10] = (to_play == 1)
    x[:, 11] = (np.asarray(passes).reshape(-1, 1) == 1)
    x[:, 12] = np.asarray(cap_diff, dtype=np.float32).reshape(-1, 1) / 10.0
    return x.reshape(n_batch, N_PLANES, size, size)


def boards_planes(boards) -> np.ndarray:
    """Input planes (B, N_PLANES, size, size) for a list of positions on the fast board."""
    cap_diff = []
    for board in boards:
        me = board.stone_to_play()
        opp = 2 if me == BLACK else BLACK
        cap_diff.append(board.captured[opp] - board.captured[me])
    return planes_from_arrays(
        np.array([board.board for board in boards], dtype=np.int8),
        np.stack([liberty_counts(board) for board in boards]),
        [board.to_play for board in boards], [-1 if board.ko is None else board.ko for board in boards],
        [board.passes for board in boards], cap_diff, boards[0].size)


def board_planes(board: FastBoard) -> np.ndarray:
    """Input planes (1, N_PLANES, size, size) for one position on the fast board."""
    return boards_planes([board])


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(x + self.bn2(self.conv2(h)))


class PolicyValueNet(nn.Module):
    """Residual CNN with policy, value and ownership heads."""

    def __init__(self, channels: int = 48, blocks: int = 4, size: int = 9) -> None:
        super().__init__()
        n = size * size
        self.config = dict(channels=channels, blocks=blocks, size=size)
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy_conv = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.policy_fc = nn.Linear(2 * n, n + 1)
        self.value_conv = nn.Sequential(nn.Conv2d(channels, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.value_fc = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())
        self.ownership_conv = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        h = self.blocks(self.stem(x))
        policy_logits = self.policy_fc(self.policy_conv(h).flatten(1))
        value = self.value_fc(self.value_conv(h).flatten(1)).squeeze(1)
        ownership = torch.tanh(self.ownership_conv(h).flatten(1))
        return policy_logits, value, ownership


def save_net(net: PolicyValueNet, path: str) -> None:
    torch.save({"config": net.config, "state_dict": net.state_dict()}, path)


def load_net(path: str) -> PolicyValueNet:
    try:
        # The file holds only tensors and a small config dict, so the safe loader is enough.
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                     # PyTorch older than 1.13 has no weights_only argument
        data = torch.load(path, map_location="cpu")
    net = PolicyValueNet(**data["config"])
    net.load_state_dict(data["state_dict"])
    net.eval()
    return net


class Evaluator:
    """Evaluates fast-board positions with a trained network (CPU, one thread)."""

    def __init__(self, path: str) -> None:
        torch.set_num_threads(1)            # the tournament allows one core
        self.net = load_net(path)

    @torch.inference_mode()
    def evaluate(self, board: FastBoard):
        """Returns (move probabilities over the 82 moves as a numpy array, value for the player to move)."""
        logits, value, _ = self.net(torch.from_numpy(board_planes(board)))
        probs = torch.softmax(logits[0], 0).numpy()
        return probs, float(value[0])

    @torch.inference_mode()
    def evaluate_batch(self, boards):
        """Evaluate several positions in one network call.

        On a CPU this is much cheaper per position than one call each (measured for the
        4x48 network: 0.77 ms for one position, 2.3 ms for eight). Returns (move
        probabilities (B, 82), values (B,)), each for the player to move in that position.
        """
        logits, values, _ = self.net(torch.from_numpy(boards_planes(boards)))
        return torch.softmax(logits, 1).numpy(), values.numpy()
