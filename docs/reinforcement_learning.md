# Reinforcement learning

Two learning methods were used while the engine was developed, both offline. Nothing is learned during a game. The starting point was v12, whose evaluation is a weighted sum of features and therefore easy to train.

**Outcome:** neither method produced settings that beat v12 in a fair test, so none of the learned values are in the final engine.

## TD learning of the evaluation weights

**Setup**
- *State:* the position at the end of the principal variation, described by its evaluation features
- *Value:* the evaluation, squashed with tanh(score / 450) so it can be compared with game results
- *Reward:* the result of the game
- *Update:* temporal difference on a linear function, θ ← θ + α · δ · x, where δ is the difference between successive value estimates and x the feature vector. Changes were clipped to keep single games from throwing the weights off.
- *Opponents:* Stockfish on a ladder that adapted to the engine's strength, rival variants, and the engine itself
- White and Black were trained separately

**Stage A** trained three generations of about 1,000 games each. A generation was kept if it did not score worse than the one before.

**Stage A2** trained four more generations and fitted the weights again from v12, on all games at once: about 188,000 positions per colour.

Strict check against v12, same openings and opponents:

| | As White | As Black | Paired tasks per colour |
|---|---|---|---|
| Stage A | +0.019 ± 0.036 | +0.006 ± 0.041 | 240 |
| Stage A2 | −0.016 ± 0.030 | −0.015 ± 0.030 | 400 |

All four differences are smaller than one standard error, so v12 kept its weights.

**What we learned**
- *Small gates are misleading.* Single generations looked good (up to +0.097), but the gains did not add up. Accepting every non-negative result keeps the lucky ones.
- *The features were the limit.* The learned weights predicted held-out results only about 0.15 % better, which suggests v12 was already close to the best this set of features allows. Strength had to come from deeper search, and that is where the later pruning work paid off.

## UCB1 for tuning

Choosing between several settings is a multi-armed bandit problem: each setting is an arm, each game a pull. UCB1 gives the next game to the arm with the highest

mean score + C · √(ln N / n)

where N is the number of games so far and n the number this arm has played. Promising settings get more games, weak ones only a few.

UCB1 picked the feature set of v7 and helped choose changes up to v10. Stage B then used it for the search and clock parameters of v12. The three arms with the most games as White:

| As White | Mean score | Games |
|---|---|---|
| `extension_2_margin_30` | 0.498 ± 0.021 | 492 |
| `lmr_after_2_moves` | 0.490 ± 0.020 | 570 |
| `current` (v12) | 0.441 ± 0.035 | 162 |

The winner then scored worse than v12 in a separate confirmation test and was dropped. The best arm of a bandit run has usually been lucky as well as good, so its score needs a second test on fresh games.

## Data

The full log is in [reports/reinforcement_learning.md](../reports/reinforcement_learning.md). The training scripts are not part of this repo.
