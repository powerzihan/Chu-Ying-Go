"""Generate self-play training data on the fast board.

Generation 0 uses tree search with random playouts; later generations pass
--net to search with the previous network (PUCT, chuying/puct.py), as in the
AlphaGo Zero training loop: search improves on the network, the next network
learns from the search.

Each worker process plays games of Chu-Ying's search against itself and saves the
positions to compressed .npz files in --out (one file per --games-per-file games),
so an interrupted run keeps everything saved so far.

Ideas taken from the literature:
* Targets for a policy-value network as in AlphaGo Zero (Silver et al., 2017):
  the search's visit distribution at the root (policy) and the game result (value).
* Playout cap randomization (KataGo; Wu, 2019): only a random 25% of the moves get
  a full search and are recorded; the other moves get a cheap search. This gives
  many more finished games (value labels) for the same compute.
* Final ownership of every point as an extra target (KataGo; Wu, 2019): under
  territory scoring, who owns each point is exactly what decides the game.
* Early moves are sampled in proportion to the visit counts (AlphaGo Zero's
  temperature 1) so that games do not all start the same way. With --net, full
  searches also add Dirichlet noise to the root priors (AlphaGo Zero; KataGo adds
  it only on full searches, as here).

Run from the repository root, for example overnight with 14 processes:
    python scripts/selfplay.py --workers 14 --games 20000 --out data/selfplay/gen0
    python scripts/selfplay.py --workers 14 --games 20000 --net chuying/weights/gen1.pt \
        --full-playouts 400 --fast-playouts 80 --out data/selfplay/gen1
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                      # noqa: E402

from chuying.agent import we_win_now                    # noqa: E402
from chuying.fast_go import BLACK, EMPTY, WHITE, FastBoard  # noqa: E402
from chuying.mcts import MCTS                           # noqa: E402
from chuying.puct import PUCTSearch                     # noqa: E402


def final_ownership(board: FastBoard) -> np.ndarray:
    """+1 / -1 / 0 per point: owned by Black / White / nobody at the end of the game.

    A stone belongs to its colour; an empty region belongs to a colour if it only
    touches that colour (the same regions that count as territory)."""
    cells, nbrs = board.board, board.nbrs
    own = np.zeros(len(cells), dtype=np.int8)
    seen = [False] * len(cells)
    for p, v in enumerate(cells):
        if v == BLACK:
            own[p] = 1
        elif v == WHITE:
            own[p] = -1
        elif not seen[p]:
            region, border = [p], set()
            seen[p] = True
            i = 0
            while i < len(region):
                for q in nbrs[region[i]]:
                    if cells[q] == EMPTY:
                        if not seen[q]:
                            seen[q] = True
                            region.append(q)
                    else:
                        border.add(cells[q])
                i += 1
            if len(border) == 1:
                own[region] = 1 if border.pop() == BLACK else -1
    return own


def play_game(searcher, rng: random.Random, args):
    """Play one self-play game. Returns the recorded positions and the game result."""
    board = FastBoard(args.size)
    n_moves = board.pass_move + 1
    positions = []                            # (cells, to_play, ko, passes, captured, policy, ply)
    ply = 0
    while not board.is_terminal() and ply < args.max_plies:
        full = rng.random() < args.p_full
        n = args.full_playouts if full else args.fast_playouts
        if args.net:
            root = searcher.search(board, float("inf"), max_iterations=n, root_noise=full)
        else:
            root = searcher.search(board, float("inf"), max_iterations=n)
        visits = np.zeros(n_moves, dtype=np.float32)
        for child in root.children:
            visits[child.move] = child.visits
        if full:
            positions.append((board.board[:], board.to_play,
                              -1 if board.ko is None else board.ko, board.passes,
                              board.captured[BLACK], board.captured[WHITE],
                              visits / visits.sum(), ply))
        # Same pass rules as the agent.
        if board.passes == 1 and we_win_now(board):
            move = board.pass_move
        else:
            if ply < args.sample_moves:       # temperature 1: sample by visit counts
                move = int(rng.choices(range(n_moves), weights=visits)[0])
            else:
                move = int(np.argmax(visits))
            if move == board.pass_move and not we_win_now(board) and visits[:-1].sum() > 0:
                move = int(np.argmax(visits[:-1]))   # never pass while behind
        board.play(move)
        ply += 1
    black, white = board.scores()
    finished = board.is_terminal()            # False if stopped by --max-plies
    return positions, black > white, black - white, finished, final_ownership(board), ply


def worker(worker_id: int, n_games: int, args) -> None:
    rng = random.Random(args.seed * 1000 + worker_id)
    if args.net:
        from chuying.net import Evaluator
        searcher = PUCTSearch(Evaluator(args.net), c_puct=args.c_puct, value_weight=args.value_weight,
                              seed=rng.randrange(2 ** 31), batch_size=args.batch_size)
    else:
        searcher = MCTS(seed=rng.randrange(2 ** 31))
    os.makedirs(args.out, exist_ok=True)
    buffer = {k: [] for k in ("board", "to_play", "ko", "passes", "captured", "policy",
                              "value", "score", "ownership", "ownership_valid", "game", "ply")}
    file_no = 0
    start = time.time()
    for g in range(n_games):
        game_id = worker_id * 1_000_000 + g
        positions, black_won, score, finished, ownership, plies = play_game(searcher, rng, args)
        for cells, to_play, ko, passes, cap_b, cap_w, policy, ply_no in positions:
            buffer["board"].append(np.array(cells, dtype=np.int8))
            buffer["to_play"].append(to_play)
            buffer["ko"].append(ko)
            buffer["passes"].append(passes)
            buffer["captured"].append((cap_b, cap_w))
            buffer["policy"].append(policy)
            # value from the point of view of the player to move: +1 win, -1 loss
            buffer["value"].append(1 if black_won == (to_play == 0) else -1)
            buffer["score"].append(score)            # black score - white score
            buffer["ownership"].append(ownership)    # +1 Black / -1 White, final position
            buffer["ownership_valid"].append(finished)
            buffer["game"].append(game_id)
            buffer["ply"].append(ply_no)            # move number in the game
        done = g + 1
        if done % args.games_per_file == 0 or done == n_games:
            path = os.path.join(args.out, f"w{worker_id:02d}_{file_no:04d}.npz")
            np.savez_compressed(
                path,
                board=np.stack(buffer["board"]), to_play=np.array(buffer["to_play"], np.int8),
                ko=np.array(buffer["ko"], np.int16), passes=np.array(buffer["passes"], np.int8),
                captured=np.array(buffer["captured"], np.int16), policy=np.stack(buffer["policy"]),
                value=np.array(buffer["value"], np.int8), score=np.array(buffer["score"], np.float32),
                ownership=np.stack(buffer["ownership"]),
                ownership_valid=np.array(buffer["ownership_valid"], bool),
                game=np.array(buffer["game"], np.int32), ply=np.array(buffer["ply"], np.int16))
            for v in buffer.values():
                v.clear()
            file_no += 1
            rate = (time.time() - start) / done
            print(f"worker {worker_id}: {done}/{n_games} games, {rate:.1f} s/game, saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/selfplay/gen0")
    parser.add_argument("--games", type=int, default=100, help="total games over all workers")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--full-playouts", type=int, default=600)
    parser.add_argument("--fast-playouts", type=int, default=100)
    parser.add_argument("--p-full", type=float, default=0.25, help="chance of a full (recorded) search")
    parser.add_argument("--sample-moves", type=int, default=10,
                        help="plies whose move is sampled by visit counts instead of the best")
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--games-per-file", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--net", default=None, help="network weights: search with PUCT instead of random playouts")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="leaves per network call with virtual loss (network search only)")
    parser.add_argument("--value-weight", type=float, default=1.0,
                        help="weight of the network value at the leaves; the rest is a random playout (with --net)")
    args = parser.parse_args()

    per_worker = [args.games // args.workers + (i < args.games % args.workers)
                  for i in range(args.workers)]
    if args.workers == 1:
        worker(0, per_worker[0], args)
        return
    from multiprocessing import Process
    procs = [Process(target=worker, args=(i, n, args)) for i, n in enumerate(per_worker) if n > 0]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
