"""Draw the two figures of the README (needs matplotlib). Run from the repository root:

    python docs/make_figures.py
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib                                        # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import Circle, Rectangle         # noqa: E402

from chuying.fast_go import BLACK, EMPTY, FastBoard, point_name  # noqa: E402
from chuying.net import Evaluator                        # noqa: E402
from chuying.puct import PUCTSearch                      # noqa: E402
from chuying.versions import VERSIONS                    # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
INK, QUIET, GRID, BAR, RED = "#1f1f1f", "#6b6b6b", "#d9d9d9", "#9aa0a6", "#c0392b"
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
matplotlib.set_loglevel("error")

# Gate matches at the tournament clock: (generation, network, opponent generation, wins, games).
GATES = [(2, "4×48", 1, 39, 40), (3, "4×48", 2, 33, 40), (4, "4×48", 3, 28, 40), (5, "4×48", 4, 26, 40),
         (6, "4×48", 5, 22, 40), (7, "6×64", 6, 35, 80), (8, "6×64", 6, 24, 40), (9, "6×64", 8, 18, 40)]


def elo(rate: float) -> float:
    return 400 * math.log10(rate / (1 - rate))


def draw_elo() -> None:
    fig, ax = plt.subplots(figsize=(8, 3.7), dpi=200)
    for i, (gen, _, versus, wins, games) in enumerate(GATES):
        value, passed = elo(wins / games), wins / games >= 0.55
        ax.bar(i, value, width=0.5, color=BAR if passed else RED, alpha=1 if passed else 0.65, zorder=2)
        ax.text(i, value + 14 if value > 0 else value - 14, f"{value:+.0f}".replace("-", "−"), ha="center",
                va="bottom" if value > 0 else "top", color=INK, fontsize=10)
        ax.text(i, -165, f"Gen {gen}", ha="center", color=INK, fontsize=10)
        ax.text(i, -185, f"vs gen {versus}\n{wins}–{games - wins}", ha="center", va="top", color=QUIET, fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8, zorder=3)
    ax.axhline(elo(0.55), color=QUIET, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(-0.62, elo(0.55), "55% gate", ha="right", va="center", color=QUIET, fontsize=9)
    ax.axvline(4.5, ymin=0.16, color=GRID, lw=1)
    ax.text(2, 690, "4 blocks × 48 channels", ha="center", color=QUIET, fontsize=9)
    ax.text(6, 690, "6 blocks × 64 channels", ha="center", color=QUIET, fontsize=9)
    ax.set_xlim(-0.6, 7.5)
    ax.set_ylim(-285, 730)
    ax.axis("off")
    fig.text(0.02, 0.955, "The small network levelled off by generation 6; the larger one added one more step",
             color=INK, fontsize=11.5, fontweight="bold")
    fig.text(0.02, 0.905, "Elo of each new network against the best network before it; red = failed the gate",
             color=QUIET, fontsize=9.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.02)
    fig.savefig(os.path.join(OUT, "elo_per_generation.png"), facecolor="white")
    plt.close(fig)


def draw_blind_spot() -> None:
    """The lost game's key position, and the search with each combination of the two changes."""
    with open(os.path.join(ROOT, "tests", "data", "blind_spot_game.json")) as f:
        moves = json.load(f)["moves"]
    played, reply = moves[-2:]
    before = FastBoard(9)
    for move in moves[:-2]:
        before.play(move)
    evaluator, rows, choice = Evaluator(VERSIONS["v8"]["net_path"]), [], None
    for fill_eyes, reply_check in ((False, 0), (True, 0), (False, 4), (True, 4)):
        root = PUCTSearch(evaluator, seed=0, batch_size=8, fill_eyes=fill_eyes, reply_check=reply_check).search(
            before.copy(), float("inf"), max_iterations=1000)
        ours = next(c for c in root.children if c.move == played)
        theirs = next((c for c in ours.children if c.move == reply), None)
        choice = max(root.children, key=lambda c: c.visits).move
        rows.append(("on" if fill_eyes else "off", "on" if reply_check else "off",
                     "not in tree" if theirs is None else str(theirs.visits),
                     f"{ours.value_sum / ours.visits:+.2f}", point_name(choice)))
        print(rows[-1], "" if theirs is None else f"prior {theirs.prior:.1e}")

    width, height = 8.0, 2.9
    fig = plt.figure(figsize=(width, height), dpi=200)
    ax = fig.add_axes([0.005, 0.01, height / width, 0.98])
    ax.set_xlim(-1.05, 8.6)
    ax.set_ylim(8.95, -0.7)
    ax.axis("off")
    ax.add_patch(Rectangle((-0.5, -0.5), 9, 9, color="#e9d9b0", zorder=0))
    for i in range(9):
        ax.plot([0, 8], [i, i], color="#8a7a5a", lw=0.6, zorder=1)
        ax.plot([i, i], [0, 8], color="#8a7a5a", lw=0.6, zorder=1)
        ax.text(i, 8.72, point_name(i)[0], ha="center", va="center", fontsize=8, color=QUIET)
        ax.text(-0.8, i, str(9 - i), ha="center", va="center", fontsize=8, color=QUIET)
    after = before.copy()
    after.play(played)
    after.play(reply)
    for p, stone in enumerate(after.board):
        if stone != EMPTY:
            ax.add_patch(Circle((p % 9, p // 9), 0.46, facecolor="#111111" if stone == BLACK else "#fafafa",
                                edgecolor="#111111", lw=0.6, zorder=3))
    for number, p, colour in (("1", played, "#ffffff"), ("2", reply, "#111111")):
        ax.text(p % 9, p // 9 + 0.03, number, ha="center", va="center", fontsize=9, fontweight="bold",
                color=colour, zorder=4)
    ax.plot(choice % 9, choice // 9, marker="^", ms=8, mfc="none", mec=RED, mew=1.4, zorder=4)

    left = height / width + 0.035
    tx = fig.add_axes([left, 0.0, 0.985 - left, 1.0])
    tx.set_xlim(0, 1)
    tx.set_ylim(1, 0)
    tx.axis("off")
    tx.text(0, 0.08, "White 2 refutes Black 1, and the search never saw it", fontsize=10.5, fontweight="bold", color=INK, va="center")
    tx.text(0, 0.17, "Search before move 1: final network, 1,000 iterations", fontsize=9, color=QUIET, va="center")
    columns = (0.0, 0.2, 0.42, 0.67, 0.87)
    names = ("fill_eyes", "reply_check", f"visits to {point_name(reply)}", f"value of {point_name(played)}", "plays")
    for x, name in zip(columns, names):
        tx.text(x, 0.32, name, fontsize=9, color=QUIET, va="center")
    tx.plot([0, 1], [0.385, 0.385], color=GRID, lw=0.8)
    for i, row in enumerate(rows):
        last = i == len(rows) - 1
        for k, (x, cell) in enumerate(zip(columns, row)):
            tx.text(x, 0.46 + 0.11 * i, cell, fontsize=10, va="center", color=RED if last and k >= 2 else INK,
                    fontweight="bold" if last else "normal")
    tx.plot([0, 1], [0.865, 0.865], color=GRID, lw=0.8)
    tx.text(0, 0.94, f"△ {point_name(choice)}: the move chosen with both changes", fontsize=9, color=QUIET, va="center")
    fig.savefig(os.path.join(OUT, "blind_spot.png"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    draw_elo()
    draw_blind_spot()
