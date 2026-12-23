"""Chu-Ying: the agent (tree search on the fast board plus everything around it).

How a move is chosen (get_move):
1. Decide the time budget (see _budget). `time_limit` is the whole remaining
   clock, not a per-move allowance.
2. If the opponent has just passed and we already win on the current score,
   pass: the game ends now and we win.
3. Otherwise search until the deadline, continuing the subtree kept from our
   previous search if there is one, and rank the root moves by visits.
4. Never pass while losing on the current score (if the opponent then passes, the
   game ends and we lose), unless pass is the only legal move. Exception: once the
   game has become abnormally long (see _may_pass_when_behind), pass so that it
   ends. Without this a losing player can keep throwing stones into the opponent's
   territory, they get captured, the position repeats, and the game never ends
   (the rules have no move limit and no superko).
   (Passing when the network called the game lost after 60 stones was also tried;
   it ended many games far too early, mostly with Black passing, and was removed.)

Every feature is a switch, so each version in chuying/versions.py stays playable.
Scores are from matches at the tournament clock (15 s + 1 s per move):
* time_manager (since v1): also spend the clock saved by earlier moves, spread over
  the estimated number of moves left. 18-2 against a fixed time per move.
* net_path (since v2): search with the policy-value network (chuying/puct.py) instead
  of random playouts (chuying/mcts.py). value_weight < 1 mixes in random playouts at
  the leaves; network only beat an equal mix 18-2.
* reuse_tree (since v7): keep the part of the search tree below our move and the
  opponent's reply (as in Pachi, Baudis 2011, and AlphaGo Zero). With random playouts
  only about 2% of a move's search was carried over, with the generation-5 network
  about 20%, because a strong network usually expects the reply. 27-13 against no reuse.
* batch_size (since v7): leaves evaluated per network call, with virtual loss.
  About 2.6x more searches per move; 49-31 against one leaf per call.
* fill_eyes and reply_check (since v8): the tree also considers filling an own "eye",
  and at a heavily visited opponent node every untried reply gets one visit. All 19
  turning points of our losses in two tournaments were opponent moves that filled
  their own eye, which the tree used to skip, so self-play never played them and the
  network gave them a prior of about 1e-5. At those 19 positions the search now sees
  the danger every time and chose another move in 11. The fix is partial: in a later
  tournament the reply was found, but in 10 of 11 cases too late to change the move
  (see the README).
"""
import time
from typing import NamedTuple, Optional

from chuying.fast_go import EMPTY, FastBoard
from chuying.mcts import MCTS, Node, ranked_moves, tree_moves


def we_win_now(board: FastBoard) -> bool:
    """Would the player to move win if the game ended right now?"""
    return board.black_wins() == (board.to_play == 0)


# Stones placed in a game (stones on the board + captured stones) after which we
# pass even when behind, so that a lost game always ends (a normal game has ~100).
LONG_GAME_STONES = 250


def stones_placed(board: FastBoard) -> int:
    """Stone moves played so far in the game (passes excluded); needs no game history."""
    return sum(1 for v in board.board if v != 0) + board.captured[1] + board.captured[2]


def same_position(a: FastBoard, b: FastBoard) -> bool:
    """True if two boards are the same game position (everything that affects play or score)."""
    return (a.board == b.board and a.to_play == b.to_play and a.ko == b.ko
            and a.passes == b.passes and a.captured == b.captured)


class SearchInfo(NamedTuple):
    """What the last call of get_move did."""
    searches: int                 # new searches (or playouts) for this move
    seconds: float                # time spent
    value: Optional[float]        # expected result for us in [-1, 1] (None: no search)


class ChuYingAgent:
    """The agent. Call reset() before a new game, then get_move(board, clock) each turn.

    Args:
        move_time: base thinking time per move in seconds.
        reserve: seconds of the clock we never use (the rules ask for at least 0.2 s).
        reuse_tree: keep the subtree of the previous search (see module docstring).
        time_manager: spend saved clock time on top of move_time.
        increment: clock increment per move in the tournament (15 s + 1 s per move).
        bank_floor: time manager: seconds of saved clock we always keep.
        max_move_time: time manager: upper limit for one move.
        net_path: policy-value network weights; None = random-playout MCTS.
        value_weight: weight of the network value in the leaf value; the rest is one
            random playout (network search only; 1 = network only).
        c_puct: PUCT exploration constant (network search only).
        batch_size: leaves evaluated per network call, with virtual loss (network search
            only; 1 = one leaf at a time).
        fill_eyes: consider filling own eyes in the tree (network search only; see
            chuying/puct.py).
        reply_check: visits per legal move after which every untried opponent reply gets
            one visit (network search only; 0 = off; see chuying/puct.py).
        seed: random seed for the search (None = nondeterministic).
    """

    name = "Chu-Ying"

    def __init__(self, move_time: float = 0.8, reserve: float = 0.3,
                 reuse_tree: bool = False, time_manager: bool = True,
                 increment: float = 1.0, bank_floor: float = 2.0, max_move_time: float = 3.0,
                 net_path: Optional[str] = None, value_weight: float = 1.0, c_puct: float = 1.5,
                 batch_size: int = 1, fill_eyes: bool = False, reply_check: float = 0.0,
                 seed: Optional[int] = None) -> None:
        self.move_time = move_time
        self.reserve = reserve
        self.reuse_tree = reuse_tree
        self.fill_eyes = fill_eyes and net_path is not None
        self.time_manager = time_manager
        self.increment = increment
        self.bank_floor = bank_floor
        self.max_move_time = max_move_time
        self.searcher, self._ranked, self.uses_net = MCTS(seed=seed), ranked_moves, False
        if net_path is not None:
            try:
                from chuying import puct              # imports torch only when a network is used
                from chuying.net import Evaluator
                self.searcher = puct.PUCTSearch(Evaluator(net_path), c_puct=c_puct,
                                                value_weight=value_weight, seed=seed,
                                                batch_size=batch_size, fill_eyes=fill_eyes,
                                                reply_check=reply_check)
                self._ranked, self.uses_net = puct.ranked_moves, True
            except Exception as error:            # never fail to load: fall back to random-playout MCTS
                print(f"Chu-Ying: could not load network {net_path!r} ({error}); using MCTS without it")
        self.reset()

    def reset(self) -> None:
        """Called before a new game: forget the tree kept from the previous search."""
        self._tree: Optional[Node] = None          # root of our previous search
        self._tree_board: Optional[FastBoard] = None  # position at that root
        self._last_move: Optional[int] = None      # the move we played from it
        self.last_search = SearchInfo(0, 0.0, None)

    def __str__(self) -> str:
        return f"{self.name} ({'PUCT + network' if self.uses_net else 'MCTS'})"

    # ------------------------------------------------------------------ helpers
    def _budget(self, board: FastBoard, remaining: Optional[float]) -> float:
        """Seconds to think about this move; never closer than `reserve` to the end of the clock."""
        if remaining is None:
            return self.move_time
        target = self.move_time
        if self.time_manager:
            # Our remaining moves are roughly half the empty points (at least 10).
            # Spending (saved clock) / (moves left) per move uses the saved time
            # evenly over the rest of the game.
            moves_left = max(10.0, board.board.count(EMPTY) / 2)
            saved = max(0.0, remaining - self.bank_floor)
            target = min(self.move_time + saved / moves_left, self.max_move_time)
        return max(0.0, min(target, remaining - self.reserve))

    def _kept_subtree(self, board: FastBoard) -> Optional[Node]:
        """The node of the previous tree for `board` (our last move, then the opponent's reply)."""
        if not self.reuse_tree or self._tree is None:
            return None
        ours = next((c for c in self._tree.children if c.move == self._last_move), None)
        if ours is None:
            return None
        after_ours = self._tree_board.copy()
        after_ours.play(self._last_move)
        for reply in ours.children:
            guess = after_ours.copy()
            guess.play(reply.move)
            if same_position(guess, board):
                reply.parent = None   # detach: the rest of the old tree can be freed
                return reply
        return None                   # the opponent's reply was never explored

    @staticmethod
    def _may_pass_when_behind(board: FastBoard) -> bool:
        """Pass although we are behind: the game has become abnormally long."""
        return stones_placed(board) >= LONG_GAME_STONES

    # ------------------------------------------------------------------ main
    def get_move(self, board: FastBoard, time_limit: Optional[float] = None) -> int:
        """Choose a move for the player to move (`board` is not changed).

        time_limit: seconds left on our whole clock; None = think for move_time.
        """
        start = time.perf_counter()
        board = board.copy()
        pass_move = board.pass_move
        deadline = start + self._budget(board, time_limit)

        searches, value, root = 0, None, None
        if board.passes == 1 and we_win_now(board):
            action = pass_move
        else:
            root = self._kept_subtree(board)
            visits_before = root.visits if root is not None else 0
            root = self.searcher.search(board, deadline, root)
            searches = root.visits - visits_before
            # Searched moves first, then every other move as a fallback.
            candidates = self._ranked(root)
            searched = set(candidates)
            candidates += [m for m in tree_moves(board, self.fill_eyes) if m not in searched]
            # While behind: do not pass (the opponent could pass and end the game), unless
            # the game has become endless; then pass so that it ends.
            if not we_win_now(board) and len(candidates) > 1:
                others = [m for m in candidates if m != pass_move]
                if self._may_pass_when_behind(board):
                    candidates = [pass_move] + others
                else:
                    candidates = others + [pass_move]
            action = candidates[0]
            value = self._value(root)

        self._tree, self._tree_board, self._last_move = root, board, action
        self.last_search = SearchInfo(searches, time.perf_counter() - start, value)
        return action

    def _value(self, root) -> Optional[float]:
        """Mean result of the most visited root move, for us, in [-1, 1]."""
        best = max(root.children, key=lambda c: c.visits, default=None)
        if best is None or best.visits == 0:
            return None
        if self.uses_net:
            return best.value_sum / best.visits
        return 2 * best.wins / best.visits - 1
