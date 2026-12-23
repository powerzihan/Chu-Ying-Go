"""Network-guided Monte Carlo tree search (PUCT), as in AlphaGo Zero.

Differences from chuying/mcts.py (UCT with random playouts):
* Leaves are evaluated by the policy-value network: the value replaces (or, with
  value_weight < 1, is mixed with) a random playout, and the policy gives every
  child a prior probability.
* Selection uses PUCT (Silver et al., 2017):
      Q(child) + c_puct * P(child) * sqrt(N(parent)) / (1 + N(child)),
  so the search concentrates on moves the network likes instead of trying every
  legal move first.
* Unvisited children get "first play urgency" = the parent's value minus a small
  reduction (as in Leela Zero / KataGo) instead of +infinity.
* value_weight mixes the network value with one random playout at each leaf,
  leaf = value_weight * v + (1 - value_weight) * playout. AlphaGo (Silver et al.,
  2016) found an equal mix (0.5) best; value_weight = 1 is pure AlphaGo Zero style.
* Optional Dirichlet noise on the root priors (self-play only) for exploration.
* Optional leaf batches (batch_size > 1, network-only leaves): several leaves are
  selected before one network call evaluates them together, which costs much less
  per position on a CPU. While a leaf waits, each node on its path carries a
  "virtual loss" (one extra visit that was lost), so the next descents of the same
  batch prefer other moves; AlphaGo Zero evaluated batches of 8 leaves this way.
* Optional eye fills (fill_eyes=True): the tree considers every legal move, as in
  AlphaGo Zero, instead of skipping points whose neighbours are all our own stones
  (the "own eye" rule of chuying/mcts.py, which keeps random playouts from killing
  their own groups). In the tree that rule is wrong when the "eye" must be filled,
  e.g. to connect a stone that is in atari; our lost tournament games turned on
  such moves, which the search (and therefore the self-play data) never contained.
* Optional reply check (reply_check > 0): at a node where the OPPONENT of the root
  player is to move and that has at least reply_check visits per legal move, every
  reply that has not been tried yet gets one visit (highest prior first). The
  policy can give a strong but unusual reply almost no prior (about 1e-5): PUCT then
  never visits it, and the first-play urgency makes this worse when the opponent
  looks lost. Eye fills have such priors because self-play never played them; one
  visit is enough, because the value network judges the position after the reply.

Values are in [-1, 1]. Each node stores the value sum from the point of view of the
player who made the move INTO the node (same convention as chuying/mcts.py).
"""
import math
import time
from typing import List, Optional

import numpy as np

from chuying.fast_go import FastBoard
from chuying.mcts import MCTS, SearchTimeout, tree_moves


class PNode:
    __slots__ = ("move", "parent", "to_play", "prior", "children", "visits", "value_sum", "expanded")

    def __init__(self, move: Optional[int], parent: Optional["PNode"], to_play: int, prior: float) -> None:
        self.move = move
        self.parent = parent
        self.to_play = to_play            # player to move at this node (0 = Black)
        self.prior = prior
        self.children: List["PNode"] = []
        self.visits = 0
        self.value_sum = 0.0
        self.expanded = False


class PUCTSearch:
    """Args:
        evaluator: chuying.net.Evaluator with the trained network.
        c_puct: exploration constant.
        value_weight: weight of the network value in the leaf value (1 = network only,
            0.5 = equal mix with one random playout).
        fpu_reduction: first-play urgency reduction for unvisited children.
        dirichlet_alpha, dirichlet_eps: root noise (only if root_noise=True in search).
        batch_size: leaves evaluated per network call (1 = one at a time). Batches are
            only used when value_weight is 1 (no random playouts).
        fill_eyes: consider filling own eyes in the tree (see the module docstring).
        reply_check: visits per legal move after which every untried opponent reply
            gets one visit (0 = off; see the module docstring).
    """

    def __init__(self, evaluator: "Evaluator", c_puct: float = 1.5, value_weight: float = 1.0,
                 fpu_reduction: float = 0.2, dirichlet_alpha: float = 0.15, dirichlet_eps: float = 0.25,
                 seed: Optional[int] = None, batch_size: int = 1, fill_eyes: bool = False,
                 reply_check: float = 0.0) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.value_weight = value_weight
        self.fpu_reduction = fpu_reduction
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.np_rng = np.random.default_rng(seed)
        self.playouts = MCTS(seed=seed)   # only used when value_weight < 1
        self.batch_size = batch_size
        self.fill_eyes = fill_eyes
        self.reply_check = reply_check
        self._root_player = 0

    # ------------------------------------------------------------------ search
    def search(self, root_board: FastBoard, deadline: float, root: Optional[PNode] = None,
               max_iterations: Optional[int] = None, root_noise: bool = False) -> PNode:
        """Run iterations until `deadline` or `max_iterations`. Returns the root."""
        if root is None:
            root = PNode(None, None, root_board.to_play, 1.0)
        self._root_player = root.to_play
        if not root.expanded and not root_board.is_terminal():
            value = self._expand(root, root_board)
            self._backpropagate(root, value)
        if root_noise and root.children:
            noise = self.np_rng.dirichlet([self.dirichlet_alpha] * len(root.children))
            for child, eta in zip(root.children, noise):
                child.prior = (1 - self.dirichlet_eps) * child.prior + self.dirichlet_eps * eta
        if self.batch_size > 1 and self.value_weight >= 1:
            return self._search_batched(root, root_board, deadline, max_iterations)
        iterations = 0
        while time.perf_counter() < deadline and (max_iterations is None or iterations < max_iterations):
            iterations += 1
            node, board = root, root_board.copy()
            while node.expanded and node.children:
                node = self._select(node)
                board.play(node.move)
            if board.is_terminal():
                value = self._terminal_value(board)
            else:
                value = self._expand(node, board)
                if self.value_weight < 1:
                    try:
                        black_won = self.playouts._playout(board, deadline)
                    except SearchTimeout:
                        break             # unfinished playout: discard this iteration
                    playout = 1.0 if black_won == (node.to_play == 0) else -1.0
                    value = self.value_weight * value + (1 - self.value_weight) * playout
            self._backpropagate(node, value)
        return root

    def _select(self, node: PNode) -> PNode:
        if (self.reply_check > 0 and node.to_play != self._root_player
                and node.visits >= self.reply_check * len(node.children)):
            untried = [c for c in node.children if c.visits == 0]
            if untried:
                return max(untried, key=lambda c: c.prior)
        sqrt_n = math.sqrt(max(1, node.visits))
        # node's value for its player to move = minus the value stored for the move into it
        parent_q = -node.value_sum / node.visits if node.visits else 0.0
        fpu = parent_q - self.fpu_reduction
        best, best_score = None, -math.inf
        c = self.c_puct
        for child in node.children:
            q = child.value_sum / child.visits if child.visits else fpu
            score = q + c * child.prior * sqrt_n / (1 + child.visits)
            if score > best_score:
                best, best_score = child, score
        return best

    def _search_batched(self, root: PNode, root_board: FastBoard, deadline: float,
                        max_iterations: Optional[int]) -> PNode:
        """The search loop with leaf batches and virtual loss (see the module docstring)."""
        iterations = 0

        def more() -> bool:
            return time.perf_counter() < deadline and (max_iterations is None or iterations < max_iterations)

        while more():
            leaves, boards, waiting = [], [], set()
            while len(leaves) < self.batch_size and more():
                node, board = root, root_board.copy()
                while node.expanded and node.children:
                    node = self._select(node)
                    board.play(node.move)
                    node.visits += 1              # virtual loss on every node of the path
                    node.value_sum -= 1.0         # (a loss for the player who chose the move)
                iterations += 1
                if board.is_terminal():           # exact result: no network call needed
                    self._remove_virtual_loss(node)
                    self._backpropagate(node, self._terminal_value(board))
                elif id(node) in waiting:         # this leaf is already in the batch
                    self._remove_virtual_loss(node)
                    iterations -= 1
                    break
                else:
                    waiting.add(id(node))
                    leaves.append(node)
                    boards.append(board)
            if leaves:
                probs, values = self.evaluator.evaluate_batch(boards)
                for node, board, p, v in zip(leaves, boards, probs, values):
                    self._add_children(node, board, p)
                    self._remove_virtual_loss(node)
                    self._backpropagate(node, float(v))
        return root

    @staticmethod
    def _remove_virtual_loss(node: PNode) -> None:
        """Undo the virtual loss on the path from `node` up to (not including) the root."""
        while node.parent is not None:
            node.visits -= 1
            node.value_sum += 1.0
            node = node.parent

    def _expand(self, node: PNode, board: FastBoard) -> float:
        """Create the children with network priors; return the value for the player to move."""
        probs, value = self.evaluator.evaluate(board)
        self._add_children(node, board, probs)
        return value

    def _add_children(self, node: PNode, board: FastBoard, probs: np.ndarray) -> None:
        """Children for the tree moves of `board`, with the network's move probabilities as priors."""
        moves = tree_moves(board, self.fill_eyes)
        priors = probs[moves]
        total = priors.sum()
        priors = priors / total if total > 0 else np.full(len(moves), 1.0 / len(moves))
        child_to_play = 1 - board.to_play
        node.children = [PNode(m, node, child_to_play, float(p)) for m, p in zip(moves, priors)]
        node.expanded = True

    @staticmethod
    def _terminal_value(board: FastBoard) -> float:
        """Exact result for the player to move at a finished game."""
        return 1.0 if board.black_wins() == (board.to_play == 0) else -1.0

    @staticmethod
    def _backpropagate(node: PNode, value: float) -> None:
        """`value` is for the player to move at `node`; the node stores it for the mover into it."""
        while node is not None:
            node.visits += 1
            node.value_sum -= value
            value = -value
            node = node.parent


def ranked_moves(root: PNode) -> List[int]:
    """Root moves from most to least visited; ties by mean value, then by the network's prior
    (so that a search cut off before its first visit still plays the network's favourite)."""
    children = sorted(root.children,
                      key=lambda c: (c.visits, c.value_sum / c.visits if c.visits else -2.0, c.prior),
                      reverse=True)
    return [c.move for c in children]
