# Reinforcement learning

Learning was tried twice. In v12 it failed, in v17 it became the core of the engine.

## Learning from self-play (v17)

**The loop**
1. The current engine plays games against itself. Every game starts with 8 or 9 random moves, so no two are alike.
2. Quiet positions are stored with the score of the search and the final result.
3. A network learns to predict both, and becomes the evaluation of the next round.

This is approximate policy evaluation and improvement: the search acts better than the raw network, and the network learns to catch up with the search. The training target combines two classic return estimates:

target = (1 − λ) · search value + λ · game result

The search value is a bootstrapped estimate, as in TD learning. The game result is a Monte Carlo return. The first round had to start from something, so it was played with the hand-set evaluation of v16.

**Results**

| Round | Played by | Positions | λ | Elo against the previous stage |
|---|---|---|---|---|
| 1 | hand-set evaluation | 2.7 million | 0.1 | +167 ± 21 |
| 2 | network 1 | 8.1 million | 0.1 | +234 ± 22 |
| 3 | network 2 | 14.1 million | 0.1 | +109 ± 18 |
| 4 | network 3, tuned search | 20.1 million | 0.15 | +69 ± 16 |

1,000 to 1,200 games each at 8,000 nodes per move, ± is the 95 % interval. Rounds 2 to 4 also reused the positions of the round before. Gains measured in self-play are usually larger than against other engines.

**What went wrong first**

The very first network was no better than the hand-set evaluation (−22 ± 26 Elo). It had seen 2.3 million positions about 60 times with λ = 0.3 and memorised the results of single games: the training error kept falling while the validation error rose. With about 10 passes and λ = 0.1, nearly the same data gave +167 Elo.

## Tuning the search with SPSA (v17)

The search has 31 numbers such as margins and reductions. SPSA changes all of them at once, randomly up or down, lets the two opposite versions play, and moves a little towards the winner. After 19,200 games the tuned version scored +20 ± 12 Elo over 2,000 new games. At four times the search effort it was +14 ± 17.

## Repeat it

```sh
.venv/bin/pip install -e ".[training]"
.venv/bin/python training/selfplay.py data/round5.bin --net src/chess_engine/core/net.bin --positions 20e6 --nodes 2000
.venv/bin/python training/train.py data/round5.bin --out data/round5.net --steps 12000 --result 0.15
.venv/bin/python training/spsa.py data/spsa.json --net data/round5.net
```

Self-play makes about 4,000 positions per second on an Apple M3. It can be stopped and restarted at any time.

## The earlier attempt (v12)

The evaluation of v12 was a weighted sum of hand-made features. TD learning adjusted the weights, θ ← θ + α · δ · x, in about 9,000 games against Stockfish, rival variants and itself.

| Strict check against v12 | As White | As Black | Paired tasks per colour |
|---|---|---|---|
| Three rounds | +0.019 ± 0.036 | +0.006 ± 0.041 | 240 |
| Four more rounds, fitted on all games | −0.016 ± 0.030 | −0.015 ± 0.030 | 400 |

Score differences, ± is one standard error. Nothing was gained, so v12 kept its weights. UCB1, a multi-armed bandit algorithm, was used to give more test games to promising settings. It chose the features of v7, but its favourite parameters for v12 failed a second test on new games.

**Why it works now:** the learned weights of v12 predicted results only 0.15 % better, so the features were the limit, not the learning. The network finds its own features. There is also far more to learn from: 45 million positions instead of fewer than 200,000 per colour.

The full log of these runs is in [reports/reinforcement_learning.md](../reports/reinforcement_learning.md).
