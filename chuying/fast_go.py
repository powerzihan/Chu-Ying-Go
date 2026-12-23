"""A fast Go board in pure Python.

Why this file exists
--------------------
The agent was built for a tournament that runs on PyGo, a pure-Python Go engine
whose legal-move list copies the whole game for every empty point. On 9x9 that takes
about 23 ms, and a random playout about 3.3 s, while tree search needs thousands of
such operations per second. This board follows the same rules exactly (see
tests/test_rules.py) and plays a random game in about 1.8 ms.

Rules (the tournament engine's, reimplemented)
----------------------------------------------
* Points are numbered y * size + x; the pass move is size * size.
* Suicide is illegal: after removing captured opponent stones, the new stone's
  group must have at least one liberty.
* Ko (PyGo's own version, which differs from textbook ko in rare cases):
    - "captured points" = the neighbors of the new stone whose (opponent)
      group has no liberty left; a group touching the new stone at two points
      is counted twice.
    - exactly one captured point:
        it equals the remembered ko point -> illegal (ko);
        else if that captured group is a single stone -> ko := new stone's point;
        else -> ko stays unchanged.
    - zero or several captured points -> ko := None.
    - a pass does not change ko.
* The game ends after two consecutive passes or when no empty point is left.
  There is no move limit and no superko, so a position can repeat.
* Scoring: each empty region that touches stones of only one color belongs to
  that color; stones themselves do not count. White adds komi; each side loses
  one point per own stone that was captured. Black wins if its score is
  strictly higher, otherwise White wins.
"""
from typing import Dict, List, Optional, Tuple

EMPTY, BLACK, WHITE = 0, 1, 2

# Komi used in the tournament for each board size.
DEFAULT_KOMI = {5: 0.5, 9: 5.5}

_NEIGHBOR_CACHE: Dict[int, List[Tuple[int, ...]]] = {}


def neighbors_table(size: int) -> List[Tuple[int, ...]]:
    """For every point, the up/down/left/right points that are on the board."""
    if size not in _NEIGHBOR_CACHE:
        table = []
        for p in range(size * size):
            y, x = divmod(p, size)
            nbrs = []
            if y > 0:
                nbrs.append(p - size)
            if y < size - 1:
                nbrs.append(p + size)
            if x > 0:
                nbrs.append(p - 1)
            if x < size - 1:
                nbrs.append(p + 1)
            table.append(tuple(nbrs))
        _NEIGHBOR_CACHE[size] = table
    return _NEIGHBOR_CACHE[size]


class FastBoard:
    """A Go position with PyGo's rules.

    Attributes:
        size: board size N.
        komi: points added to White's score.
        board: list of N*N values in {EMPTY, BLACK, WHITE}.
        to_play: 0 if Black moves next, 1 if White moves next.
        ko: PyGo's remembered ko point, or None.
        passes: number of consecutive passes so far.
        captured: captured[c] = number of stones of color c that were captured.
    """

    __slots__ = ("size", "komi", "board", "to_play", "ko", "passes", "captured",
                 "pass_move", "nbrs")

    def __init__(self, size: int = 9, komi: Optional[float] = None) -> None:
        self.size = size
        self.komi = DEFAULT_KOMI.get(size, 7.5) if komi is None else komi
        self.board = [EMPTY] * (size * size)
        self.to_play = 0
        self.ko: Optional[int] = None
        self.passes = 0
        self.captured = [0, 0, 0]  # index by color; index 0 unused
        self.pass_move = size * size
        self.nbrs = neighbors_table(size)

    def copy(self) -> "FastBoard":
        fb = FastBoard.__new__(FastBoard)
        fb.size, fb.komi, fb.pass_move, fb.nbrs = self.size, self.komi, self.pass_move, self.nbrs
        fb.board = self.board[:]
        fb.to_play, fb.ko, fb.passes = self.to_play, self.ko, self.passes
        fb.captured = self.captured[:]
        return fb

    # ---------------------------------------------------------------- queries
    def stone_to_play(self) -> int:
        return BLACK if self.to_play == 0 else WHITE

    def is_terminal(self) -> bool:
        return self.passes >= 2 or EMPTY not in self.board

    def group(self, p: int) -> Tuple[List[int], set]:
        """Stones and liberties of the group that contains the stone at point p."""
        board, nbrs = self.board, self.nbrs
        color = board[p]
        stones, liberties = [p], set()
        seen = {p}
        i = 0
        while i < len(stones):
            for q in nbrs[stones[i]]:
                v = board[q]
                if v == EMPTY:
                    liberties.add(q)
                elif v == color and q not in seen:
                    seen.add(q)
                    stones.append(q)
            i += 1
        return stones, liberties

    def _has_liberty_besides(self, q: int, p: int) -> bool:
        """Does the group of the stone at q have a liberty other than point p?

        Same answer as checking group(q)'s liberties, but stops at the first liberty
        found, which is much faster for the usual case of a group with many liberties.
        """
        board, nbrs = self.board, self.nbrs
        color = board[q]
        stack, seen = [q], {q}
        while stack:
            s = stack.pop()
            for r in nbrs[s]:
                v = board[r]
                if v == EMPTY:
                    if r != p:
                        return True
                elif v == color and r not in seen:
                    seen.add(r)
                    stack.append(r)
        return False

    def _analyze(self, p: int):
        """Check a stone move at empty point p for the player to move.

        Returns None if the move is illegal, otherwise (groups_to_remove, new_ko).
        Uses the current board (before the stone is placed): an opponent group is
        captured if p is its only liberty.
        """
        board, nbrs = self.board, self.nbrs
        me = self.stone_to_play()
        opp = WHITE if me == BLACK else BLACK
        captured_points = []          # one entry per neighbor point, like PyGo
        captured_groups = []          # distinct groups to remove
        captured_stones = set()
        has_liberty = False
        for q in nbrs[p]:
            v = board[q]
            if v == EMPTY:
                has_liberty = True
            elif v == opp:
                if q in captured_stones:
                    # Same captured group touching p at another point: PyGo counts it again.
                    captured_points.append(q)
                elif not self._has_liberty_besides(q, p):   # p was its last liberty
                    stones = self.group(q)[0]
                    captured_points.append(q)
                    captured_groups.append(stones)
                    captured_stones.update(stones)
            elif not has_liberty and self._has_liberty_besides(q, p):
                has_liberty = True    # our group keeps a liberty other than p

        new_ko = self.ko
        if len(captured_points) == 1:
            if captured_points[0] == self.ko:
                return None           # PyGo KoException
            if len(captured_groups[0]) == 1:
                new_ko = p
        else:
            new_ko = None

        if not captured_groups and not has_liberty:
            return None               # suicide (PyGo SelfDestructException)
        return captured_groups, new_ko

    def is_legal(self, move: int) -> bool:
        if self.is_terminal():
            return False
        if move == self.pass_move:
            return True
        if not 0 <= move < self.pass_move or self.board[move] != EMPTY:
            return False
        return self._analyze(move) is not None

    def legal_moves(self) -> List[int]:
        """Legal points in order, then pass (empty once the game is over)."""
        if self.is_terminal():
            return []
        board = self.board
        moves = [p for p in range(self.pass_move)
                 if board[p] == EMPTY and self._analyze(p) is not None]
        moves.append(self.pass_move)
        return moves

    # ---------------------------------------------------------------- actions
    def try_play(self, point: int) -> bool:
        """Play a stone at `point` if that is legal and return True; otherwise change
        nothing and return False. One legality check instead of two (is_legal + play),
        used by playouts. `point` must be a board point, not pass."""
        if self.board[point] != EMPTY or self.is_terminal():
            return False
        result = self._analyze(point)
        if result is None:
            return False
        self._place(point, result)
        return True

    def _place(self, point: int, result) -> None:
        """Put the stone of the player to move at `point` (already checked by _analyze)."""
        groups_to_remove, new_ko = result
        me = self.stone_to_play()
        self.board[point] = me
        for stones in groups_to_remove:
            for s in stones:
                self.board[s] = EMPTY
            self.captured[WHITE if me == BLACK else BLACK] += len(stones)
        self.ko = new_ko
        self.passes = 0
        self.to_play = 1 - self.to_play

    def play(self, move: int) -> None:
        """Apply a move. Raises ValueError for an illegal stone move."""
        if self.is_terminal():
            return                    # moves after the end of the game are ignored
        if move == self.pass_move:
            self.passes += 1
            self.to_play = 1 - self.to_play
            return
        if not 0 <= move < self.pass_move or self.board[move] != EMPTY:
            raise ValueError(f"illegal move {move}: point is not empty")
        result = self._analyze(move)
        if result is None:
            raise ValueError(f"illegal move {move}: suicide or ko")
        self._place(move, result)

    # ---------------------------------------------------------------- scoring
    def scores(self) -> Tuple[float, float]:
        """(black score, white score) with PyGo's territory scoring."""
        board, nbrs = self.board, self.nbrs
        territory = [0, 0, 0]
        seen = [False] * len(board)
        for start in range(len(board)):
            if board[start] != EMPTY or seen[start]:
                continue
            region, border = [start], set()
            seen[start] = True
            i = 0
            while i < len(region):
                for q in nbrs[region[i]]:
                    v = board[q]
                    if v == EMPTY:
                        if not seen[q]:
                            seen[q] = True
                            region.append(q)
                    else:
                        border.add(v)
                i += 1
            if len(border) == 1:
                territory[border.pop()] += len(region)
        black = territory[BLACK] - self.captured[BLACK]
        white = territory[WHITE] + self.komi - self.captured[WHITE]
        return black, white

    def black_wins(self) -> bool:
        black, white = self.scores()
        return black > white

    # ---------------------------------------------------------------- display
    def __str__(self) -> str:
        chars = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        rows = []
        for y in range(self.size):
            rows.append(" ".join(chars[v] for v in self.board[y * self.size:(y + 1) * self.size]))
        return "\n".join(rows)


# ---------------------------------------------------------------- coordinates
COLUMNS = "ABCDEFGHJKLMNOPQRST"       # Go boards skip the letter I


def point_name(move: int, size: int = 9) -> str:
    """Move index -> board coordinate, e.g. 40 -> 'E5' on 9x9 (row 1 is at the bottom)."""
    if move == size * size:
        return "pass"
    return COLUMNS[move % size] + str(size - move // size)


def parse_point(text: str, size: int = 9) -> Optional[int]:
    """Board coordinate (or 'pass') -> move index; None if it is not on the board."""
    text = text.strip().upper()
    if text == "PASS":
        return size * size
    if len(text) < 2 or text[0] not in COLUMNS[:size] or not text[1:].isdigit():
        return None
    row = size - int(text[1:])
    return row * size + COLUMNS.index(text[0]) if 0 <= row < size else None
