"""Chu-Ying: a self-play Go agent for the 9x9 board.

Modules:
    fast_go  -- a fast Go board with the tournament's rules
    mcts     -- Monte Carlo tree search with random playouts (the first versions)
    net      -- policy-value network (policy, value, ownership heads) and its input features
    puct     -- network-guided tree search (PUCT, as in AlphaGo Zero)
    agent    -- ChuYingAgent: time budget, tree reuse, pass rule
    versions -- the settings of every version, v0 to v8
    weights/ -- the trained networks
"""
