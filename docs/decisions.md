# Technical decisions

## Measure every change

A change was kept only if it scored better in games. Early versions played their predecessor. That proved too insensitive, so later ones were judged against a pool of opponents. From v13 on, paired tests were used: candidate and baseline play the same openings against the same opponents, and the difference has to be at least one standard error. The bar was first set at two standard errors and lowered during the training runs, because the stricter rule risked throwing away small real gains.

## Version history

Scores count a win as 1 and a draw as 0.5. "±" is one standard error.

| Version | Change | Result |
|---|---|---|
| v1 | baseline: material only, alpha-beta at depth 2 | |
| v2 | iterative deepening, transposition table, piece-square tables | |
| v3 | quiescence search | 97 wins, 3 losses against v2 |
| v4 | clock formula | 0.695 against v3 (200 games) |
| v5 | killer moves | 0.608 against v4 |
| v6 | root move ordering, more time for critical moves | 0.670 against v5 |
| v7 | incremental evaluation, principal variation search, history, check extension | best arm of a UCB1 run |
| v8 | own string board instead of python-chess | 0.635 against v7 (100 games) |
| v9 | time per move depends on the material left | about 0.48 against the pool (v8: 0.44) |
| v10 | mate distance, king shelter, mop-up in won endgames | 0.533 against the pool (v9: 0.342) |
| v11 | different draw values for White and Black | +0.072 ± 0.036 against v10 |
| v12 | late move reductions as White | +0.142 ± 0.065 as White |
| v13 | null-move, reverse futility and futility pruning | White +0.043 ± 0.041, Black +0.095 ± 0.042 |
| v14 | late move and delta pruning as White | White +0.077 ± 0.038 |
| v15 | opening book as White | White +0.052 ± 0.033 |
| **v16** | **replaced by variant B** | **+0.113 ± 0.038 as White, +0.113 ± 0.043 as Black against v15** |

## Why v16 is a different engine

Three variants were developed in parallel to the main line. Variant B, with its own evaluation and more aggressive pruning for both colours, scored about 0.6 to 0.8 against v12 to v15. To rule out that it was only good against our own line, it was compared with v15 on a neutral pool of Stockfish levels and variants A and C. It was better with both colours, so it became the engine.

## Tried and rejected

- **Learned evaluation weights and UCB1-tuned parameters:** no gain, see [reinforcement learning](reinforcement_learning.md)
- **Opening book as Black:** −0.247 ± 0.045. The same book helped as White.
- **Book built from the engine's own deep searches:** White +0.040 ± 0.042, Black −0.223 ± 0.045
- **Static exchange evaluation for ordering captures:** 14 % fewer nodes, no gain in games

## Known limits

- Margins, reductions and the clock reserve are set by hand.
- In our tests, variant C was about as strong or stronger.
- There is no opening book; the table in the engine is empty.
