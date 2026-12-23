"""Unattended generation loop: self-play -> training -> gate -> next self-play.

The AlphaGo Zero / KataGo cycle, run overnight on one PC. Each iteration for generation g:

1. Self-play with the current best network (scripts/selfplay.py), or with random playouts
   if there is no network yet (generation 0).
2. Train two networks on the self-play data of all generations (or the last --window):
   one of the main size and one of the other size, on the same data (KataGo trains the
   next network size alongside the current one and switches once it is stronger).
   Training may use a different Python (--train-python), e.g. an environment with a
   CUDA build of PyTorch.
3. Gate (scripts/match.py, paired random openings): the new main-size network against the
   current best. It is promoted at >= 55% (AlphaGo Zero's threshold); a result from 50% up
   to 55% is extended with another match on new openings before deciding. The very first
   network has no opponent and is promoted directly.
4. Size check: the new network of the other size against the best (only logged).

Everything goes into --data-dir: self-play files, weights, and logs (loop/loop_log.txt and
one file per step). The networks in chuying/weights/ are never changed.

Examples (from the repository root):
    python scripts/loop.py --tiny            # the whole cycle in one or two minutes
    python scripts/loop.py --max-gens 9      # from scratch at full size (several days)

--tiny only shows that every step works; its networks are far too weak to play well.
"""
import argparse
import datetime
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "data", "loop")     # changed by --data-dir

# Settings of --tiny: a few small games, one short training run, two generations.
TINY = dict(max_gens=2, games=8, workers=2, games_per_file=4, full_playouts=40, fast_playouts=10,
            epochs=2, match_games=4, match_workers=2, match_move_time=0.05, no_size_check=True,
            data_dir="data/tiny")


def log(message: str) -> None:
    """Print a time-stamped line and append it to loop_log.txt."""
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)
    with open(os.path.join(LOG_DIR, "loop_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(name: str, cmd) -> tuple:
    """Run one step as a subprocess; its output goes to <name>.txt in the log directory.

    Returns (exit code, output text).
    """
    path = os.path.join(LOG_DIR, f"{name}.txt")
    log(f"start {name}: {' '.join(cmd)}")
    start = time.time()
    with open(path, "w", encoding="utf-8") as out:
        code = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    log(f"end {name}: exit code {code}, {(time.time() - start) / 60:.1f} min (output in {path})")
    return code, text


def match_score(text: str):
    """(wins, games) of agent A from scripts/match.py output, or None."""
    found = re.search(r" won (\d+)/(\d+) = ", text)
    return (int(found.group(1)), int(found.group(2))) if found else None


def summary_lines(text: str) -> str:
    """The result lines of a match, for the loop log."""
    keys = (" won ", ", as White ", "distinct games", "opening pairs", "losses on time")
    return " | ".join(line.strip() for line in text.splitlines() if any(k in line for k in keys))


def play_match(name: str, a_net: str, b_net: str, args, seed: int):
    """Match between two networks with the v3 search settings and --match-batch leaves per
    network call; returns (wins of A, games)."""
    extra = f",batch_size={args.match_batch}" if args.match_batch > 1 else ""
    if args.match_move_time:
        extra += f",move_time={args.match_move_time},time_manager=False"
    cmd = [sys.executable, "scripts/match.py", "--a", f"v3:net_path='{a_net}'{extra}",
           "--b", f"v3:net_path='{b_net}'{extra}", "--games", str(args.match_games),
           "--workers", str(args.match_workers), "--opening-plies", "2", "--seed", str(seed)]
    code, text = run(name, cmd)
    score = match_score(text) if code == 0 else None
    log(f"{name}: {summary_lines(text) if score else 'FAILED (see its output file)'}")
    return score


def main():
    global LOG_DIR
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiny", action="store_true",
                        help="two very small generations from scratch, to try the whole cycle")
    parser.add_argument("--gen", type=int, default=0, help="first self-play generation of this run")
    parser.add_argument("--best", default=None,
                        help="current best network of the main size (none: start with random playouts)")
    parser.add_argument("--main-size", choices=("4x48", "6x64"), default="4x48",
                        help="network size that plays self-play and goes through the gate")
    parser.add_argument("--max-gens", type=int, default=3, help="number of generations to run")
    parser.add_argument("--data-dir", default="data", help="where self-play data, weights and logs go")
    parser.add_argument("--games", type=int, default=10000, help="self-play games per generation")
    parser.add_argument("--workers", type=int, default=14, help="self-play worker processes")
    parser.add_argument("--games-per-file", type=int, default=20)
    parser.add_argument("--full-playouts", type=int, default=400, help="searches for a recorded move")
    parser.add_argument("--fast-playouts", type=int, default=80, help="searches for the other moves")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--window", type=int, default=0,
                        help="train on the last N generations of data (0 = all generations)")
    parser.add_argument("--train-python", default=sys.executable,
                        help="Python used for training (e.g. one with a CUDA build of PyTorch)")
    parser.add_argument("--match-games", type=int, default=40)
    parser.add_argument("--match-workers", type=int, default=8)
    parser.add_argument("--match-move-time", type=float, default=0.0,
                        help="fixed seconds per move in matches (0 = the tournament time manager)")
    parser.add_argument("--gate", type=float, default=0.55, help="win rate needed for promotion")
    parser.add_argument("--no-size-check", action="store_true",
                        help="train only the main size and skip the size match")
    parser.add_argument("--selfplay-batch", type=int, default=1,
                        help="leaves per network call in self-play (1 = one at a time)")
    parser.add_argument("--match-batch", type=int, default=1,
                        help="leaves per network call in the gate and size matches")
    args = parser.parse_args()
    if args.tiny:
        vars(args).update(TINY)

    base = args.data_dir.replace("\\", "/")       # forward slashes also work on Windows, and are safe
    LOG_DIR = os.path.join(ROOT, base, "loop")   # inside the agent spec string given to match.py
    os.makedirs(LOG_DIR, exist_ok=True)
    best = args.best.replace("\\", "/") if args.best else None
    main_size = (4, 48) if args.main_size == "4x48" else (6, 64)
    other_size = (6, 64) if main_size == (4, 48) else (4, 48)
    log(f"loop started: generations {args.gen}..{args.gen + args.max_gens - 1}, best {best}")

    for g in range(args.gen, args.gen + args.max_gens):
        out_dir = f"{base}/selfplay/gen{g}"

        # 1. Self-play of generation g with the best network.
        if glob.glob(os.path.join(ROOT, out_dir, "*.npz")):
            # selfplay.py numbers its files from 0, so a second run would overwrite them.
            log(f"{out_dir} already has files; stopping instead of overwriting them")
            return
        cmd = [sys.executable, "scripts/selfplay.py", "--workers", str(args.workers),
               "--games", str(args.games), "--seed", str(100 + g),
               "--full-playouts", str(args.full_playouts), "--fast-playouts", str(args.fast_playouts),
               "--games-per-file", str(args.games_per_file), "--out", out_dir]
        if best:
            cmd += ["--net", best, "--value-weight", "1.0", "--batch-size", str(args.selfplay_batch)]
        code, _ = run(f"gen{g}_selfplay", cmd)
        if code != 0:
            log("self-play failed; stopping")
            return

        # 2. Train the next network of each size on the same data window.
        first = 0 if args.window <= 0 else max(0, g - args.window + 1)
        data = [f"{base}/selfplay/gen{k}" for k in range(first, g + 1)
                if glob.glob(os.path.join(ROOT, base, "selfplay", f"gen{k}", "*.npz"))]
        nets = {}
        for size in (main_size,) if args.no_size_check else (main_size, other_size):
            blocks, channels = size
            name = f"gen{g + 1}_{blocks}x{channels}"
            path = f"{base}/weights/{name}.pt"
            code, _ = run(f"{name}_train", [
                args.train_python, "scripts/train.py", "--data", *data, "--blocks", str(blocks),
                "--channels", str(channels), "--epochs", str(args.epochs), "--out", path,
                "--log", f"{base}/train_logs/{name}.csv"])
            if code == 0 and os.path.exists(os.path.join(ROOT, path)):
                nets[size] = path

        # 3. Gate for the new network of the main size.
        new = nets.get(main_size)
        if new is None:
            log(f"{args.main_size} training failed; keeping the current best")
        elif best is None:
            best = new
            log(f"first network: {best}")
        else:
            score = play_match(f"gen{g + 1}_gate", new, best, args, seed=0)
            if score and 0.5 <= score[0] / score[1] < args.gate:
                more = play_match(f"gen{g + 1}_gate_extra", new, best, args, seed=1)
                if more:
                    score = (score[0] + more[0], score[1] + more[1])
            if score and score[0] / score[1] >= args.gate:
                best = new
                log(f"gate passed ({score[0]}/{score[1]}): new best {best}")
            else:
                log(f"gate not passed ({score}); keeping {best}")

        # 4. Size check (logged only; switching the main size is decided by hand).
        if other_size in nets and best:
            play_match(f"gen{g + 1}_size", nets[other_size], best, args, seed=0)

    log(f"loop finished; best {args.main_size}: {best}")


if __name__ == "__main__":
    main()
