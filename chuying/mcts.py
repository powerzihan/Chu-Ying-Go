"""Monte Carlo tree search with random playouts (the baseline search, version v0-v1).

The four standard steps (select with UCT, expand, simulate, backpropagate) on
chuying.fast_go.FastBoard, built to never lose on time:

* The deadline is checked between iterations and inside every playout; an
  unfinished playout is thrown away, so the search stops on time.
* Playouts never fill their own single-point eyes and stop after a move cap,
  because random play under PyGo's rules (no superko) can otherwise go on forever.
* Pass is an ordinary move in the tree, so the search itself judges whether
  passing is good. This matters because PyGo uses territory scoring: stones do
  not count, so filling your own territory loses points.

References: UCT (Kocsis & Szepesvari, 2006). The eye rule and the move cap in
playouts are standard practice in Monte Carlo Go programs (e.g. Pachi, Baudis 2011).
"""
import math
import random
import time
from typing import List, Optional

from chuying.fast_go import EMPTY, FastBoard


class SearchTimeout(Exception):
    """Raised inside a playout when the deadline has passed."""


class Node:
    """A search-tree node.

    `wins` counts wins for the player who made the move INTO this node, so a
    parent compares its children by wins / visits from its own point of view.
    """

    __slots__ = ("move", "parent", "to_play", "children", "untried", "visits", "wins")

    def __init__(self, move: Optional[int], parent: Optional["Node"], to_play: int,
                 untried: List[int]):
        self.move = move
        self.parent = parent
        self.to_play = to_play        # 0 = Black, 1 = White moves at this node
        self.children: List["Node"] = []
        self.untried = untried        # legal moves not expanded yet
        self.visits = 0
        self.wins = 0.0


def tree_moves(board: FastBoard, fill_eyes: bool = False) -> List[int]:
    """Moves considered in the tree: all legal moves (pass included) except filling own eyes,
    or, with fill_eyes, all legal moves."""
    if board.is_terminal():
        return []
    if fill_eyes:
        return board.legal_moves()
    me = board.stone_to_play()
    return [m for m in board.legal_moves()
            if m == board.pass_move or not is_own_eye(board, m, me)]


def is_own_eye(board: FastBoard, point: int, stone: int) -> bool:
    """A simple eye: an empty point whose neighbours are all our own stones."""
    cells = board.board
    for q in board.nbrs[point]:
        if cells[q] != stone:
            return False
    return True


class MCTS:
    """UCT search with random playouts on the fast board.

    Args:
        exploration: the constant c in the UCT formula.
        playout_cap: maximum number of moves in one playout.
        check_every: how many playout moves between two clock checks.
        seed: random seed (None = nondeterministic).
    """

    def __init__(self, exploration: float = 2 ** 0.5, playout_cap: int = 300,
                 check_every: int = 16, seed: Optional[int] = None) -> None:
        self.exploration = exploration
        self.playout_cap = playout_cap
        self.check_every = check_every
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ search
    def search(self, root_board: FastBoard, deadline: float, root: Optional[Node] = None,
               max_iterations: Optional[int] = None) -> Node:
        """Run iterations until `deadline` (a time.perf_counter() value) or until
        `max_iterations` playouts are done (used by self-play). Returns the root.

        `root` may be a subtree kept from the previous move for exactly this position;
        the search then continues from its statistics instead of starting from zero.
        """
        if root is None:
            root = Node(None, None, root_board.to_play, tree_moves(root_board))
        iterations = 0
        while time.perf_counter() < deadline and (max_iterations is None or iterations < max_iterations):
            iterations += 1
            board = root_board.copy()
            node = self._select_and_expand(root, board)
            try:
                black_won = self._playout(board, deadline)
            except SearchTimeout:
                break                 # unfinished playout: discard it, keep the tree
            self._backpropagate(node, board, black_won)
        return root

    def _select_and_expand(self, node: Node, board: FastBoard) -> Node:
        # Selection: walk down fully expanded nodes by UCT.
        while not node.untried and node.children:
            node = self._best_uct_child(node)
            board.play(node.move)
        # Expansion: add one untried move as a new child.
        if node.untried:
            move = node.untried.pop(self.rng.randrange(len(node.untried)))
            board.play(move)
            child = Node(move, node, board.to_play, tree_moves(board))
            node.children.append(child)
            node = child
        return node

    def _best_uct_child(self, node: Node) -> Node:
        log_n = math.log(node.visits)
        c = self.exploration
        best, best_score = None, -1.0
        for child in node.children:
            if child.visits == 0:
                return child
            score = child.wins / child.visits + c * math.sqrt(log_n / child.visits)
            if score > best_score:
                best, best_score = child, score
        return best

    def _playout(self, board: FastBoard, deadline: float) -> bool:
        """Random playout from `board` (modified in place). Returns True if Black wins."""
        randrange = self.rng.randrange
        n_points = board.pass_move
        moves = 0
        while not board.is_terminal() and moves < self.playout_cap:
            if moves % self.check_every == 0 and time.perf_counter() >= deadline:
                raise SearchTimeout
            me = board.stone_to_play()
            cells = board.board
            empties = [p for p in range(n_points) if cells[p] == EMPTY]
            # Try empty points in uniformly random order (lazy Fisher-Yates: draw one,
            # move the last one into its place) until one is legal and not our own eye.
            while empties:
                i = randrange(len(empties))
                p = empties[i]
                empties[i] = empties[-1]
                empties.pop()
                if not is_own_eye(board, p, me) and board.try_play(p):
                    break
            else:
                board.play(board.pass_move)   # nothing useful left to play
            moves += 1
        return board.black_wins()     # PyGo scoring on the final (or capped) position

    def _backpropagate(self, node: Node, board: FastBoard, black_won: bool) -> None:
        while node is not None:
            node.visits += 1
            if node.parent is not None:
                # The player who moved into `node` is the one to move at its parent.
                mover_is_black = node.parent.to_play == 0
                if mover_is_black == black_won:
                    node.wins += 1
            node = node.parent


def ranked_moves(root: Node) -> List[int]:
    """Root moves from most to least visited (ties broken by win rate)."""
    children = sorted(root.children,
                      key=lambda c: (c.visits, c.wins / c.visits if c.visits else 0.0),
                      reverse=True)
    return [c.move for c in children]
