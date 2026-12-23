"""Play against Chu-Ying on a 9x9 board.

    python play.py                    # a window; you are Black
    python play.py --color white      # Chu-Ying moves first
    python play.py --text             # in the terminal: type moves like E5, or "pass"
    python play.py --version v2       # an earlier, weaker version (v0 to v8)

Rules: the tournament's (see chuying/fast_go.py). The game ends after two passes. Only
empty points surrounded by one colour count, and dead stones stay on the board, so
capture them before you pass. White gets 5.5 points of komi.
"""
import argparse
import queue
import threading

from chuying.agent import ChuYingAgent
from chuying.fast_go import BLACK, EMPTY, FastBoard, parse_point, point_name
from chuying.versions import LATEST, VERSIONS

SIZE = 9


def result_text(board: FastBoard, human: int) -> str:
    black, white = board.scores()
    winner = 0 if board.black_wins() else 1
    who = "You win" if winner == human else "Chu-Ying wins"
    return f"{who}: Black {black:g}, White {white:g}"


def move_text(agent: ChuYingAgent, move: int) -> str:
    """The agent's move with its own estimate of its winning chance."""
    info = agent.last_search
    text = f"Chu-Ying: {point_name(move, SIZE)}"
    if info.value is not None:
        text += f"  ({(info.value + 1) / 2:.0%} to win, {info.searches} searches)"
    return text


# ---------------------------------------------------------------- terminal
def board_text(board: FastBoard, last=None) -> str:
    """The board with coordinates; the last move is in brackets."""
    lines = ["    " + " ".join(point_name(c, SIZE)[0] for c in range(SIZE))]
    for r in range(SIZE):
        row = "".join(("(" if r * SIZE + c == last else ")" if c and r * SIZE + c - 1 == last else " ")
                      + ".XO"[board.board[r * SIZE + c]] for c in range(SIZE))
        lines.append(f"{SIZE - r:2} {row}{')' if last == r * SIZE + SIZE - 1 else ' '}{SIZE - r}")
    return "\n".join(lines + [lines[0]])


def play_text(agent: ChuYingAgent, human: int) -> None:
    board, last = FastBoard(SIZE), None
    print("X is Black, O is White. Type a move (E5), pass, or quit.")
    while not board.is_terminal():
        if board.to_play == human:
            print("\n" + board_text(board, last))
            try:
                text = input("Your move: ").strip()
            except EOFError:
                return
            if text.lower() in ("quit", "q", "exit"):
                return
            move = parse_point(text, SIZE)
            if move is None or not board.is_legal(move):
                print("That move is not possible here.")
                continue
        else:
            move = agent.get_move(board)
            print(move_text(agent, move))
        board.play(move)
        last = move
    print("\n" + board_text(board, last))
    print(result_text(board, human))


# ---------------------------------------------------------------- window
class Window:
    """A small Tk window. The agent thinks in a background thread, so the window stays alive."""

    CELL, MARGIN = 56, 44

    def __init__(self, agent: ChuYingAgent, human: int) -> None:
        import tkinter as tk
        self.agent, self.human = agent, human
        self.answers: "queue.Queue" = queue.Queue()
        self.game = 0                      # so that a move from an abandoned game is ignored
        self.root = tk.Tk()
        self.root.title("Chu-Ying")
        self.root.resizable(False, False)
        side = 2 * self.MARGIN + (SIZE - 1) * self.CELL
        self.canvas = tk.Canvas(self.root, width=side, height=side, bg="#e9d9b0", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        bar = tk.Frame(self.root)
        bar.pack(fill="x", padx=10, pady=8)
        self.status = tk.Label(bar, anchor="w", font=("TkDefaultFont", 11))
        self.status.pack(side="left", fill="x", expand=True)
        tk.Button(bar, text="New game", command=self.new_game).pack(side="right")
        tk.Button(bar, text="Pass", command=lambda: self.human_move(SIZE * SIZE)).pack(side="right", padx=6)
        self.new_game()
        self.root.after(50, self.poll)

    def new_game(self) -> None:
        if getattr(self, "thinking", False):
            return                         # wait for the move being searched
        self.game += 1
        self.board, self.last, self.note, self.thinking = FastBoard(SIZE), None, "", False
        self.agent.reset()
        self.next_turn()

    def next_turn(self) -> None:
        if self.board.is_terminal():
            self.note = result_text(self.board, self.human)
        elif self.board.to_play != self.human:
            self.thinking = True
            board, game = self.board.copy(), self.game
            threading.Thread(target=lambda: self.answers.put((game, self.agent.get_move(board))),
                             daemon=True).start()
        self.draw()

    def poll(self) -> None:
        """Pick up the agent's move (Tk may only be used from the main thread)."""
        while not self.answers.empty():
            game, move = self.answers.get()
            if game == self.game:
                self.thinking = False
                self.note = move_text(self.agent, move)
                self.play(move)
        self.root.after(50, self.poll)

    def play(self, move: int) -> None:
        self.board.play(move)
        self.last = move
        self.next_turn()

    def human_move(self, move: int) -> None:
        if self.thinking or self.board.is_terminal() or self.board.to_play != self.human:
            return
        if self.board.is_legal(move):
            self.play(move)
        else:
            self.note = "That move is not possible here."
            self.draw()

    def on_click(self, event) -> None:
        col = round((event.x - self.MARGIN) / self.CELL)
        row = round((event.y - self.MARGIN) / self.CELL)
        if 0 <= col < SIZE and 0 <= row < SIZE:
            self.human_move(row * SIZE + col)

    def draw(self) -> None:
        c, cell, m = self.canvas, self.CELL, self.MARGIN
        c.delete("all")
        end = m + (SIZE - 1) * cell
        for i in range(SIZE):
            at = m + i * cell
            c.create_line(m, at, end, at, fill="#6f5f3f")
            c.create_line(at, m, at, end, fill="#6f5f3f")
            c.create_text(at, m - 30, text=point_name(i, SIZE)[0], fill="#6f5f3f")
            c.create_text(m - 30, at, text=str(SIZE - i), fill="#6f5f3f")
        for p, stone in enumerate(self.board.board):
            if stone == EMPTY:
                continue
            x, y, r = m + p % SIZE * cell, m + p // SIZE * cell, cell * 0.46
            c.create_oval(x - r, y - r, x + r, y + r, width=1, outline="#111111",
                          fill="#111111" if stone == BLACK else "#fafafa")
            if p == self.last:
                c.create_oval(x - 6, y - 6, x + 6, y + 6, width=2,
                              outline="#fafafa" if stone == BLACK else "#111111")
        turn = "Chu-Ying is thinking..." if self.thinking else "" if self.board.is_terminal() else "Your move"
        self.status.config(text="   ".join(t for t in (self.note, turn) if t))


def main() -> None:
    parser = argparse.ArgumentParser(description="Play against Chu-Ying on a 9x9 board.")
    parser.add_argument("--color", choices=("black", "white"), default="black", help="your colour (Black moves first)")
    parser.add_argument("--version", choices=sorted(VERSIONS), default=LATEST, help="opponent version")
    parser.add_argument("--seconds", type=float, default=1.0, help="thinking time per move")
    parser.add_argument("--text", action="store_true", help="play in the terminal instead of a window")
    args = parser.parse_args()

    agent = ChuYingAgent(**{**VERSIONS[args.version], "move_time": args.seconds})
    human = 0 if args.color == "black" else 1
    if args.text:
        play_text(agent, human)
        return
    try:
        window = Window(agent, human)
    except Exception as error:                 # no display, or Python without Tk
        print(f"Could not open a window ({error}); playing in the terminal instead.")
        play_text(agent, human)
        return
    window.root.mainloop()


if __name__ == "__main__":
    main()
