"""Head-to-head match between two versions of the agent at the tournament clock.

Every new version played the previous one this way: colours alternate, both sides have
15 s plus 1 s per move, and the result is the win rate with its standard error. Losses
on time count as losses.

Paired random openings (--opening-plies N): two network agents with value_weight 1.0
search almost deterministically, so without help the same game is replayed again and
again and 20 games carry the information of about 2. With N > 0, games 2k and 2k+1
start from the same random opening of N moves (points off the edge, drawn from the
seed), and each agent plays it once as Black and once as White. This is the usual
"opening book + colour swap" protocol of engine testing: every game is different, and
an unbalanced opening helps both agents equally. The report then also gives the score
per opening pair and its standard error, and always the number of distinct games.

Examples (run from the repository root):
    python scripts/match.py --a v1 --b v0 --games 20 --workers 2
    python scripts/match.py --a v0 --b random --games 4
    python scripts/match.py --a "v2:c_puct=2.5" --b v2 --games 40 --workers 8 --opening-plies 2

A Chu-Ying version can be changed for one experiment with name:key=value,key=value
(keys are ChuYingAgent arguments). The versions are listed in chuying/versions.py.
"""
import argparse
import ast
import math
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chuying.agent import ChuYingAgent                      # noqa: E402
from chuying.fast_go import FastBoard, point_name           # noqa: E402
from chuying.versions import VERSIONS                       # noqa: E402


class RandomAgent:
    """Plays a random legal move; passes only when nothing else is legal."""

    def get_move(self, board: FastBoard, time_limit=None) -> int:
        moves = board.legal_moves()
        return random.choice(moves[:-1]) if len(moves) > 1 else moves[0]


def parse_spec(spec: str):
    """'v0:move_time=1.6,reuse_tree=True' -> ('v0', {'move_time': 1.6, 'reuse_tree': True})."""
    name, _, rest = spec.partition(":")
    overrides = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        overrides[key.strip()] = ast.literal_eval(value.strip())
    return name, overrides


def make_agent(spec: str):
    """Build a fresh agent from its name (with optional overrides for Chu-Ying versions)."""
    name, overrides = parse_spec(spec)
    if name in VERSIONS:
        return ChuYingAgent(**{**VERSIONS[name], **overrides})
    if name == "random":
        return RandomAgent()
    raise ValueError(f"unknown agent {name!r}; choose from {sorted(VERSIONS) + ['random']}")


def random_opening(size: int, plies: int, seed: int):
    """The first `plies` moves of a game: distinct random points off the edge.

    Fewer than 5 stones cannot capture anything, so these moves are always legal.
    """
    inner = [r * size + c for r in range(1, size - 1) for c in range(1, size - 1)]
    return random.Random(seed).sample(inner, plies)


def play_game(black, white, size: int, time_limit: float, increment: float, opening=()):
    """Play one game from the given opening with the tournament's clock rules.

    Each move's duration is taken off the mover's clock, a clock at or below zero loses
    the game, and then the increment is added. The opening moves are played before the
    clocks start.
    """
    board = FastBoard(size)
    for move in opening:
        board.play(move)
    agents, clocks, times = (black, white), [time_limit, time_limit], ([], [])
    moves = list(opening)
    while not board.is_terminal():
        player = board.to_play
        start = time.perf_counter()
        move = agents[player].get_move(board.copy(), clocks[player])
        took = time.perf_counter() - start
        clocks[player] -= took
        times[player].append(took)
        if clocks[player] <= 0:
            return dict(black_won=player == 1, clocks=clocks, times=times, moves=moves)
        clocks[player] += increment
        board.play(move)
        moves.append(move)
    return dict(black_won=board.black_wins(), clocks=clocks, times=times, moves=moves)


def play_one(job):
    """Play one game. Agent A is Black in even-numbered games, White in odd ones.

    Games 2k and 2k+1 form a pair: with an opening, both start from the same one.
    """
    index, a_name, b_name, size, time_limit, increment, plies, seed = job
    a, b = make_agent(a_name), make_agent(b_name)
    a_black = index % 2 == 0
    opening = random_opening(size, plies, seed * 1_000_003 + index // 2) if plies else []
    start = time.time()
    g = play_game(a, b, size, time_limit, increment, opening) if a_black else \
        play_game(b, a, size, time_limit, increment, opening)
    a_side, b_side = (0, 1) if a_black else (1, 0)
    return dict(index=index, a_black=a_black, a_won=g["black_won"] == a_black,
                a_times=g["times"][a_side], b_times=g["times"][b_side],
                a_forfeit=g["clocks"][a_side] <= 0, b_forfeit=g["clocks"][b_side] <= 0,
                opening=opening, moves=tuple(g["moves"]), seconds=time.time() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", required=True, help="agent A (e.g. v1)")
    parser.add_argument("--b", required=True, help="agent B (e.g. v0, random)")
    parser.add_argument("--games", type=int, default=20, help="number of games (even = fair colours)")
    parser.add_argument("--workers", type=int, default=1, help="games played in parallel (one CPU core each)")
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--time-limit", type=float, default=15.0)
    parser.add_argument("--increment", type=float, default=1.0)
    parser.add_argument("--opening-plies", type=int, default=0,
                        help="random opening moves played before the agents start; each opening "
                             "is played twice with colours swapped (0 = empty board)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random openings")
    args = parser.parse_args()

    jobs = [(i, args.a, args.b, args.size, args.time_limit, args.increment,
             args.opening_plies, args.seed) for i in range(args.games)]
    results = []
    start = time.time()
    print(f"{args.a} vs {args.b}: {args.games} games on {args.size}x{args.size}, "
          f"clock {args.time_limit:g} s + {args.increment:g} s/move, {args.workers} worker(s)"
          + (f", paired random openings of {args.opening_plies} moves (seed {args.seed})"
             if args.opening_plies else ""), flush=True)
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(play_one, jobs):
            results.append(r)
            note = " (B lost on time)" if r["b_forfeit"] else " (A lost on time)" if r["a_forfeit"] else ""
            opening = " ".join(point_name(m, args.size) for m in r["opening"])
            print(f"  game {r['index'] + 1:3d}: {'opening ' + opening + ', ' if opening else ''}"
                  f"A as {'Black' if r['a_black'] else 'White'} "
                  f"{'won' if r['a_won'] else 'lost'}{note}, A max move {max(r['a_times'], default=0):.3f} s, "
                  f"{len(r['moves'])} moves, {r['seconds']:.0f} s", flush=True)

    n = len(results)
    wins = sum(r["a_won"] for r in results)
    p = wins / n
    se = math.sqrt(p * (1 - p) / n)
    black = [r for r in results if r["a_black"]]
    white = [r for r in results if not r["a_black"]]
    a_times = [t for r in results for t in r["a_times"]]
    b_times = [t for r in results for t in r["b_times"]]
    print(f"\n{args.a} won {wins}/{n} = {p:.1%} +- {se:.1%} (SE); "
          f"95% CI {max(0, p - 1.96 * se):.1%} to {min(1, p + 1.96 * se):.1%}")
    print(f"{args.a} as Black {sum(r['a_won'] for r in black)}/{len(black)}, "
          f"as White {sum(r['a_won'] for r in white)}/{len(white)}")
    # Repeated games add no information: count the distinct move sequences.
    print(f"distinct games: {len({r['moves'] for r in results})} of {n}")
    if args.opening_plies:
        # Score per opening pair (1, 0.5 or 0); the pairs are the independent samples.
        by_index = {r["index"]: r for r in results}
        pairs = [(by_index[i]["a_won"] + by_index[i + 1]["a_won"]) / 2
                 for i in range(0, n - 1, 2) if i in by_index and i + 1 in by_index]
        if len(pairs) >= 2:
            mean = sum(pairs) / len(pairs)
            sd = math.sqrt(sum((x - mean) ** 2 for x in pairs) / (len(pairs) - 1))
            print(f"opening pairs ({len(pairs)}): {args.a} won both {pairs.count(1.0)}, "
                  f"split {pairs.count(0.5)}, lost both {pairs.count(0.0)}; "
                  f"score {mean:.1%} +- {sd / math.sqrt(len(pairs)):.1%} (SE over pairs)")
    print(f"move time {args.a}: avg {sum(a_times) / len(a_times):.3f} s, max {max(a_times):.3f} s; "
          f"{args.b}: avg {sum(b_times) / len(b_times):.3f} s, max {max(b_times):.3f} s")
    print(f"losses on time: {args.a} {sum(r['a_forfeit'] for r in results)}, "
          f"{args.b} {sum(r['b_forfeit'] for r in results)}; total {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
