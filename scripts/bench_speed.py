"""Measure the costs that decide the design, on ONE CPU thread (as in the tournament).

1. A uniform random playout on the fast board (chuying/fast_go.py).
2. One network evaluation (batch of 1) for several network sizes.
3. Network-guided search (PUCT) with the final network, with and without leaf batches.

Run from the repository root while nothing else is using the CPU:
    python scripts/bench_speed.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch                                               # noqa: E402

from chuying.fast_go import FastBoard                      # noqa: E402
from chuying.mcts import MCTS                              # noqa: E402
from chuying.net import Evaluator, PolicyValueNet, board_planes  # noqa: E402
from chuying.puct import PUCTSearch                        # noqa: E402
from chuying.versions import LATEST, VERSIONS              # noqa: E402

torch.set_num_threads(1)


def time_per_call(fn, seconds: float = 2.0) -> float:
    fn()                                                   # warm-up
    n, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        fn()
        n += 1
    return (time.perf_counter() - start) / n


def main():
    mcts = MCTS(seed=0)
    playout = time_per_call(lambda: mcts._playout(FastBoard(9), float("inf")))
    print(f"random playout from the empty board: {playout * 1000:.2f} ms")

    x = torch.from_numpy(board_planes(FastBoard(9)))
    for blocks, channels in ((2, 32), (4, 32), (4, 48), (6, 64), (6, 96)):
        net = PolicyValueNet(channels, blocks).eval()
        params = sum(p.numel() for p in net.parameters())
        with torch.inference_mode():
            t = time_per_call(lambda: net(x))
        print(f"network {blocks} blocks x {channels} channels ({params / 1e3:.0f}k parameters): "
              f"{t * 1000:.2f} ms per evaluation")

    evaluator = Evaluator(VERSIONS[LATEST]["net_path"])
    for batch_size in (1, 8):
        search = PUCTSearch(evaluator, seed=0, batch_size=batch_size)
        start = time.perf_counter()
        root = search.search(FastBoard(9), start + 2.0)
        print(f"PUCT search with the {LATEST} network, {batch_size} leaves per call: "
              f"{root.visits / (time.perf_counter() - start):.0f} searches per second")


if __name__ == "__main__":
    main()
