"""The settings of every Chu-Ying version (constructor arguments of ChuYingAgent).

Every new feature got a switch and older versions keep it switched off, so any version
can still be played against any other (scripts/match.py). Scores are from 20 or 40 games
at the tournament clock; from v3 on, from paired random openings.
"""
import os
from typing import Any, Dict

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


def _weights(generation: int) -> str:
    return os.path.join(WEIGHTS, f"gen{generation}.pt")


_BASE: Dict[str, Any] = dict(move_time=0.8, reserve=0.3, time_manager=True)
_BATCHED = dict(_BASE, batch_size=8, reuse_tree=True)

VERSIONS: Dict[str, Dict[str, Any]] = {
    # UCT with uniform random playouts, fixed 0.8 s per move.
    "v0": dict(_BASE, time_manager=False),
    # Time manager (and a 3.4x faster board, which every version now uses). Beat v0 19-1.
    "v1": dict(_BASE),
    # PUCT with the generation-1 network, leaves evaluated by the network only.
    "v2": dict(_BASE, net_path=_weights(1)),
    # Generation-2 network (4x48). Beat v2 39-1.
    "v3": dict(_BASE, net_path=_weights(2)),
    # Generation-3 network (4x48). Beat v3 33-7.
    "v4": dict(_BASE, net_path=_weights(3)),
    # Generation-4 network (4x48). Beat v4 28-12.
    "v5": dict(_BASE, net_path=_weights(4)),
    # Generation-5 network (4x48). Beat v5 26-14.
    "v6": dict(_BASE, net_path=_weights(5)),
    # Generation-6 network, now 6x64, with leaf batches and subtree reuse. Beat v6 35-5.
    "v7": dict(_BATCHED, net_path=_weights(6)),
    # Generation-8 network (beat generation 6 49-31) and the eye-fill fix.
    "v8": dict(_BATCHED, net_path=_weights(8), fill_eyes=True, reply_check=4),
}
LATEST = "v8"
