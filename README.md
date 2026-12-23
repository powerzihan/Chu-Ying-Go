# Chu-Ying (褚嬴)

[![tests](https://github.com/powerzihan/chu-ying-go/actions/workflows/tests.yml/badge.svg)](https://github.com/powerzihan/chu-ying-go/actions/workflows/tests.yml)

A 9×9 Go agent that learned only from its own games: an AlphaZero-style policy-value network and tree search, trained from scratch on one PC over nine generations, and built to play on **one CPU core with 15 seconds on the clock**.

- **Results.** It beat all six of the course's reference agents in every practice run, and played 346 games in seven class tournaments against fields of 10 to 51 agents: 287 wins, 59 losses, places 2 to 6, and no loss on time.
- **Most interesting part.** Its losses came from a [blind spot that self-play had created](#a-blind-spot-made-by-self-play) and could not reveal.
- **What it runs on.** Its own Go board in plain Python, NumPy, and PyTorch for the network. No external Go engine.

The agent is named after Chu Ying (褚嬴), the Go master in the 2020 Chinese series *Hikaru no Go* (棋魂): a court player of the Liang dynasty whose spirit stays in a Go board for centuries, still looking for the divine move.

## Play it

```bash
git clone https://github.com/powerzihan/chu-ying-go
cd chu-ying-go
pip install numpy torch
python play.py                  # opens a board; you are Black
python play.py --text           # the same in the terminal
python play.py --version v2     # an earlier, weaker version (v0 to v8)
```

No GPU is needed.

## How it works

```mermaid
flowchart LR
    A[Self-play<br/>10,000–20,000 games] --> B[Train on all<br/>generations so far]
    B --> C{At least 55% against<br/>the best network?}
    C -- yes --> D[New best network]
    C -- no --> E[Keep the old one]
    D --> A
    E --> A
```

**Fast board** ([`fast_go.py`](chuying/fast_go.py)). The tournament engine takes 23 ms to list the legal moves and 3.3 s for one random playout. This board follows the same rules, including the engine's unusual ko rule, and needs 1.8 ms per playout.

**Network** ([`net.py`](chuying/net.py)). 13 input planes, 6 residual blocks of 64 channels (470k parameters), and three heads: policy, value, and final ownership of each point, which is used only in training.

**Search** ([`puct.py`](chuying/puct.py)). PUCT as in AlphaGo Zero. Leaves are evaluated eight at a time with virtual loss, which gives about 2.6 times more searches per move, and the useful part of the tree is kept for the next move. In total that is 1,000 to 1,300 searches per move.

**Time and passing** ([`agent.py`](chuying/agent.py)). Saved clock time is spread over the moves that are left, with 0.3 s always in reserve. The agent never passes a lost position unless the game has become endless.

**Training loop** ([`loop.py`](scripts/loop.py)). Runs unattended: self-play on 14 CPU processes (5 to 7 hours per generation), 10 to 20 minutes of training on a GPU, then a match that decides whether the new network replaces the old one.

## Experiments

Each version played the previous one at the tournament clock. From v3 on, every match starts from random two-move openings, each played twice with colours swapped: without them, two nearly deterministic agents repeat the same three or four games.

| Version | Change | Against the previous version | Tests of single changes |
|---|---|---|---|
| v0 | Tree search with random playouts | – | |
| v1 | 3.4× faster playouts, time manager | 19–1 | time manager alone 18–2 |
| v2 | Generation-1 network guides the search | 20–0 ¹ | network-only leaves vs. half playouts 18–2 |
| v3–v6 | Generations 2 to 5 (4×48) | 39–1, 33–7, 28–12, 26–14 | |
| v7 | Generation 6 (6×64), leaf batches, tree reuse | 35–5 | 6×64 vs. 4×48 29–11; batches 49–31; reuse 27–13 |
| v8 | Generation 8, eye-fill fix | not played as a whole | generation 8 vs. 6 49–31 ²; fix 34–46 (see below) |

¹ Played with half playouts at the leaves; the final v2 is the network-only variant that beat it.<br/>
² 24–16 in the gate match and 25–15 in a second match with the final search settings.

![Elo gain of each generation](docs/figures/elo_per_generation.png)

What did not help: training on only the last four generations (18–22, still short of data), other exploration constants (no clear difference), and generations 7 and 9, which lost to their predecessors.

| Class tournament | Version | Agents (9×9) | Won–lost | Place |
|---|---|---|---|---|
| Dec 11 | v1 | 10 | 32–4 | 2 |
| Dec 12 | v2 | 13 | 40–8 | 3 |
| Dec 13 | v4 | 24 | 46–6 | 4 |
| Dec 14 | v7 | 31 | 42–8 | 3 |
| Dec 14, evening | v7 | 38 | 44–8 | 4 |
| Dec 15 | v8 | 50 | 41–13 | 6 |
| Dec 16 | v8 | 51 | 42–12 | 5 |

These were preview runs. The other agents were improving too, so the places do not compare v7 with v8.

## A blind spot made by self-play

All 14 losses of the Dec 13 and Dec 14 (morning) tournaments were replayed and every move was searched again. A turning point is a drop of at least 0.8 in the agent's value (on a scale from −1 to 1) between two of its moves. There were 19, and **every one was an opponent move that filled its own eye**.

![The blind spot in one position](docs/figures/blind_spot.png)

**Cause.** The tree used a rule meant for random playouts: never fill your own eye. That is usually good advice, but sometimes the fill rescues a stone that is about to be captured. The search never considered such moves, so self-play never contained them, so the network learned to give them almost no probability (10⁻⁶ to 10⁻⁴). Playing against itself could not reveal the problem, because both sides had the same gap. Wang et al. (2023) exploited KataGo through a related weakness of self-play.

**Fix.** Two changes, and the table above shows that neither works alone:

1. `fill_eyes`: the tree holds every legal move.
2. `reply_check`: once an opponent node has four visits per legal move, every reply that is still unvisited gets one visit. One is enough to raise the alarm, because the value network judges the position after the reply correctly.

At all 19 turning points the search now sees the danger, and at 11 it chooses another move.

**It was only a partial fix.** In the Dec 15 tournament, v8 lost 13 games, and 11 of them still turned on an eye fill. The search now finds the reply, but often too late: with about 60 legal replies, the check starts only once the position after the bad move has been visited about 240 times, out of roughly 1,000 searches for the whole move, and by then its average looks good. Searched again, 10 of those 11 positions still gave the same move. In direct play the fix even scored 34–46 against the same agent without it, since that opponent never plays the moves it guards against.

**Next steps.** Give rescuing eye fills a higher prior, or check them first, and put such positions into the training data so that the network itself learns them.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest                          # rules, network inputs, search, agent, blind spot
python scripts/loop.py --tiny             # two very small generations in one or two minutes
python scripts/match.py --a v8 --b v7 --games 40 --workers 8 --opening-plies 2
python scripts/bench_speed.py             # speed of playouts, networks and search
```

The rules test replays 42 games recorded on the tournament engine, about 11,000 positions, and compares the complete state after every move. The full training run used 100,000 self-play games (2.73 million positions); the data is not in this repository, but `scripts/loop.py` generates it again.

```
chuying/     board, search, network, agent, the settings of every version, trained weights
scripts/     self-play, training, generation loop, matches, speed benchmark
tests/       29 tests and their reference games
docs/        the original five-page report, figures
play.py      play against the agent
```

This is a standalone version of my final project for CSCI 0410/1411 at Brown University, fall 2026. The course's engine and templates are not included. The search builds the same trees as the tournament agent. The [report](docs/report.pdf) was written before the Dec 15 tournament, so the limits of the fix are described only here.

## References

- Silver et al. (2017). [Mastering the game of Go without human knowledge](https://doi.org/10.1038/nature24270). *Nature* 550.
- Silver et al. (2016). [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961). *Nature* 529.
- Wu (2019). [Accelerating self-play learning in Go](https://arxiv.org/abs/1902.10565) (KataGo): ownership target, playout cap randomization, liberty features.
- Wang et al. (2023). [Adversarial policies beat superhuman Go AIs](https://arxiv.org/abs/2211.00241). ICML.
- Kocsis and Szepesvári (2006). Bandit based Monte-Carlo planning. ECML.
- Baudiš and Gailly (2011). Pachi: state of the art open source Go program. ACG 13.
- [Leela Zero](https://github.com/leela-zero/leela-zero): first-play urgency.

MIT License.
