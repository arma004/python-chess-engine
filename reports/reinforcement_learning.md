# Training log: TD learning (stage A) and UCB1 tuning (stage B)

Raw log. The summary and the conclusions are in [docs/reinforcement_learning.md](../docs/reinforcement_learning.md).

**Stockfish calibration (v12)**

| Elo | White score | Black score |
|---|---|---|
| 1320 | 0.80 | 0.82 |
| 1600 | 0.50 | 0.53 |
| 1900 | 0.30 | 0.28 |
| 2200 | 0.10 | 0.20 |

Starting ladder: White 1600, Black 1630

2026-11-19  --- restart: Stockfish Move Overhead 30 ms (it lost 18/160 calibration games on time), calibration repeated ---
**Stockfish calibration (v12)**

| Elo | White score | Black score |
|---|---|---|
| 1320 | 0.75 | 0.78 |
| 1600 | 0.53 | 0.47 |
| 1900 | 0.35 | 0.20 |
| 2200 | 0.17 | 0.15 |

Starting ladder: White 1643, Black 1577

**Stage A generation 1: training games**
- white: 495 games W/D/L 239/73/183, score 0.557, incidents 0, clock left min 0.21 s, avg 1.66 s
- black: 502 games W/D/L 208/71/223, score 0.485, incidents 0, clock left min 0.28 s, avg 1.55 s
- Stockfish ladder now: White 1693, Black 1677
- squash scale fitted on the results: tanh(score / 450)
- TD white: 25913 of 26876 PV leaves used, 495 games, mean |delta| 0.050, alpha 0.2; largest changes: Pmg[36] +5.0, Pmg[46] -5.0, Pmg[49] -5.0, Pmg[51] -5.0, Pmg[54] +5.0, Peg[54] +5.0
- TD black: 26405 of 27589 PV leaves used, 501 games, mean |delta| 0.049, alpha 0.2; largest changes: Pmg[27] +5.0, Pmg[42] -5.0, Pmg[45] -5.0, Pmg[48] +5.0, Pmg[51] -5.0, Pmg[53] +5.0

**Gate a_gen1_gate_white (white)**: paired difference +0.077 ± 0.052 over 150 tasks
- candidate: 150 games W/D/L 74/16/60, score 0.547, incidents 0, clock left min 0.25 s, avg 1.69 s
- baseline: 150 games W/D/L 65/11/74, score 0.470, incidents 0, clock left min 0.26 s, avg 1.63 s

**Gate a_gen1_gate_black (black)**: paired difference +0.003 ± 0.046 over 150 tasks
- candidate: 150 games W/D/L 73/15/62, score 0.537, incidents 0, clock left min 0.23 s, avg 1.65 s
- baseline: 150 games W/D/L 70/20/60, score 0.533, incidents 0, clock left min 0.23 s, avg 1.65 s

**Stage A generation 1: decisions** white: accepted; black: accepted

**Stage A generation 2: training games**
- white: 512 games W/D/L 271/49/192, score 0.577, incidents 0, clock left min 0.19 s, avg 1.59 s
- black: 491 games W/D/L 202/63/226, score 0.476, incidents 0, clock left min 0.18 s, avg 1.43 s
- Stockfish ladder now: White 1793, Black 1727
- TD white: 27613 of 28612 PV leaves used, 511 games, mean |delta| 0.051, alpha 0.2; largest changes: Peg[19] +5.0, Peg[29] +5.0, Pmg[36] +5.0, Peg[47] +5.0, Pmg[51] -5.0, Peg[51] -5.0
- TD black: 27792 of 28925 PV leaves used, 491 games, mean |delta| 0.049, alpha 0.2; largest changes: Peg[23] +5.0, Pmg[28] +5.0, Peg[47] +5.0, Pmg[49] +5.0, Pmg[51] -5.0, Pmg[52] -5.0

**Gate a_gen2_gate_white (white)**: paired difference +0.003 ± 0.048 over 150 tasks
- candidate: 150 games W/D/L 65/11/74, score 0.470, incidents 0, clock left min 0.31 s, avg 1.66 s
- baseline: 150 games W/D/L 59/22/69, score 0.467, incidents 0, clock left min 0.26 s, avg 1.74 s

**Gate a_gen2_gate_black (black)**: paired difference +0.057 ± 0.046 over 150 tasks
- candidate: 150 games W/D/L 70/16/64, score 0.520, incidents 0, clock left min 0.22 s, avg 1.64 s
- baseline: 150 games W/D/L 62/15/73, score 0.463, incidents 0, clock left min 0.26 s, avg 1.45 s

**Stage A generation 2: decisions** white: accepted; black: accepted

**Stage A generation 3: training games**
- white: 487 games W/D/L 209/69/209, score 0.500, incidents 0, clock left min 0.19 s, avg 1.57 s
- black: 500 games W/D/L 193/81/226, score 0.467, incidents 0, clock left min 0.20 s, avg 1.46 s
- Stockfish ladder now: White 1793, Black 1777
- TD white: 27326 of 28252 PV leaves used, 486 games, mean |delta| 0.050, alpha 0.2; largest changes: Pmg[34] +5.0, Pmg[39] -5.0, Pmg[51] -5.0, Pmg[52] -5.0, Pmg[55] +5.0, Nmg[27] +5.0
- TD black: 27697 of 28852 PV leaves used, 498 games, mean |delta| 0.049, alpha 0.2; largest changes: Peg[27] -5.0, Pmg[30] +5.0, Pmg[50] -5.0, Pmg[51] -5.0, Pmg[54] +5.0, Peg[55] -5.0

**Gate a_gen3_gate_white (white)**: paired difference -0.017 ± 0.047 over 150 tasks
- candidate: 150 games W/D/L 74/11/65, score 0.530, incidents 0, clock left min 0.21 s, avg 1.64 s
- baseline: 150 games W/D/L 76/12/62, score 0.547, incidents 0, clock left min 0.26 s, avg 1.70 s

**Gate a_gen3_gate_black (black)**: paired difference +0.097 ± 0.048 over 150 tasks
- candidate: 150 games W/D/L 71/13/66, score 0.517, incidents 0, clock left min 0.28 s, avg 1.69 s
- baseline: 150 games W/D/L 55/16/79, score 0.420, incidents 0, clock left min 0.29 s, avg 1.71 s

**Stage A generation 3: decisions** white: rejected; black: accepted

**Gate a_gen3_strict_white (white)**: paired difference +0.019 ± 0.036 over 240 tasks
- candidate: 240 games W/D/L 102/21/117, score 0.469, incidents 0, clock left min 0.20 s, avg 1.83 s
- baseline: 240 games W/D/L 94/28/118, score 0.450, incidents 0, clock left min 0.20 s, avg 1.85 s

**Gate a_gen3_strict_black (black)**: paired difference +0.006 ± 0.041 over 240 tasks
- candidate: 240 games W/D/L 89/28/123, score 0.429, incidents 0, clock left min 0.19 s, avg 1.49 s
- baseline: 240 games W/D/L 88/27/125, score 0.423, incidents 0, clock left min 0.21 s, avg 1.50 s

**Stage A generation 3: strict check against v12** white: +0.019 ± 0.036 -> not yet 2 SE; black: +0.006 ± 0.041 -> not yet 2 SE

**Stage A result**
- white: no generation passed the strict check: v12 unchanged
- black: no generation passed the strict check: v12 unchanged

**Stage A result**
- white: no generation passed the strict check: v12 unchanged
- black: no generation passed the strict check: v12 unchanged

**Stage A2 fit before generation 4 (white)**: 80852 PV leaves from 1492 games (generations 1-3), mean |delta| 0.050, mean change 0.37 cp, 4 weights at the ±limit; largest changes: isolated_pawn -5.0, passed_4 +5.0, passed_5 +5.0, king_shield_1 +5.0, Pmg[51] -5.0, Pmg[52] -4.2

**Stage A2 fit before generation 4 (black)**: 81894 PV leaves from 1490 games (generations 1-3), mean |delta| 0.048, mean change 0.36 cp, 2 weights at the ±limit; largest changes: passed_5 +5.0, king_shield_1 +5.0, doubled_pawn -4.2, isolated_pawn -4.2, passed_4 +3.9, Pmg[51] -3.9

**Stage A2 generation 4: training games**
- white: 489 games W/D/L 211/51/227, score 0.484, incidents 0, clock left min 0.23 s, avg 1.61 s
- black: 479 games W/D/L 184/44/251, score 0.430, incidents 0, clock left min 0.22 s, avg 1.52 s
- Stockfish ladder now: White 1743, Black 1777

**Stage A2 fit before generation 5 (white)**: 106584 PV leaves from 1981 games (generations 1-4), mean |delta| 0.050, mean change 0.46 cp, 4 weights at the ±limit; largest changes: Pmg[52] -7.1, Pmg[51] -6.1, Qmg[59] -5.3, Bmg[58] -5.0, isolated_pawn -5.0, passed_4 +5.0

**Stage A2 fit before generation 5 (black)**: 107052 PV leaves from 1967 games (generations 1-4), mean |delta| 0.049, mean change 0.44 cp, 3 weights at the ±limit; largest changes: Pmg[51] -6.0, passed_4 +5.0, passed_5 +5.0, king_shield_1 +5.0, Pmg[52] -4.5, doubled_pawn -4.2

**Stage A result**
- white: no generation passed the strict check: v12 unchanged
- black: no generation passed the strict check: v12 unchanged

**Stage A2 generation 5: training games**
- white: 487 games W/D/L 223/70/194, score 0.530, incidents 1, clock left min 0.00 s, avg 1.54 s
- black: 491 games W/D/L 168/63/260, score 0.406, incidents 0, clock left min 0.24 s, avg 1.44 s
- Stockfish ladder now: White 1743, Black 1677

**Stage A2 fit before generation 6 (white)**: 133554 PV leaves from 2467 games (generations 1-5), mean |delta| 0.050, mean change 0.53 cp, 5 weights at the ±limit; largest changes: Pmg[52] -9.4, Pmg[51] -7.0, Qmg[59] -6.2, Bmg[58] -5.7, Pmg[48] +5.4, isolated_pawn -5.0

**Stage A2 fit before generation 6 (black)**: 134408 PV leaves from 2457 games (generations 1-5), mean |delta| 0.049, mean change 0.51 cp, 3 weights at the ±limit; largest changes: Pmg[51] -6.7, Pmg[52] -6.0, Pmg[28] +5.1, passed_4 +5.0, passed_5 +5.0, king_shield_1 +5.0

**Stage A2 generation 6: training games**
- white: 485 games W/D/L 184/76/225, score 0.458, incidents 0, clock left min 0.21 s, avg 1.56 s
- black: 497 games W/D/L 209/73/215, score 0.494, incidents 0, clock left min 0.20 s, avg 1.46 s
- Stockfish ladder now: White 1643, Black 1627

**Stage A2 fit before generation 7 (white)**: 160966 PV leaves from 2951 games (generations 1-6), mean |delta| 0.050, mean change 0.60 cp, 6 weights at the ±limit; largest changes: Pmg[52] -9.8, Pmg[51] -8.1, Bmg[58] -6.0, Qmg[59] -5.9, Pmg[36] +5.9, Pmg[48] +5.7

**Stage A2 fit before generation 7 (black)**: 162526 PV leaves from 2954 games (generations 1-6), mean |delta| 0.049, mean change 0.57 cp, 5 weights at the ±limit; largest changes: Pmg[52] -7.6, Pmg[51] -7.3, Pmg[28] +5.1, Bmg[61] -5.1, doubled_pawn -5.0, isolated_pawn -5.0

**Stage A2 generation 7: training games**
- white: 505 games W/D/L 248/67/190, score 0.557, incidents 0, clock left min 0.29 s, avg 1.58 s
- black: 480 games W/D/L 193/58/229, score 0.463, incidents 0, clock left min 0.25 s, avg 1.50 s
- Stockfish ladder now: White 1743, Black 1677

**Stage A2 fit final (white)**: 188407 PV leaves from 3454 games (generations 1-7), mean |delta| 0.050, mean change 0.65 cp, 6 weights at the ±limit; largest changes: Pmg[52] -10.8, Pmg[51] -8.8, Pmg[48] +6.9, Pmg[36] +6.6, Pmg[35] +6.5, Bmg[61] -6.5

**Stage A2 fit final (black)**: 188602 PV leaves from 3433 games (generations 1-7), mean |delta| 0.050, mean change 0.64 cp, 5 weights at the ±limit; largest changes: Pmg[52] -9.2, Pmg[51] -9.0, Pmg[28] +6.3, Bmg[61] -6.2, Pmg[48] +5.3, Nmg[45] +5.0

**Gate a2_strict_white (white)**: paired difference -0.016 ± 0.030 over 400 tasks
- candidate: 400 games W/D/L 175/42/183, score 0.490, incidents 0, clock left min 0.24 s, avg 1.74 s
- baseline: 400 games W/D/L 178/49/173, score 0.506, incidents 0, clock left min 0.21 s, avg 1.73 s

**Gate a2_strict_black (black)**: paired difference -0.015 ± 0.030 over 400 tasks
- candidate: 400 games W/D/L 163/46/191, score 0.465, incidents 0, clock left min 0.20 s, avg 1.64 s
- baseline: 400 games W/D/L 169/46/185, score 0.480, incidents 0, clock left min 0.20 s, avg 1.59 s

**Stage A2 result (strict check against v12)**
- white: -0.016 ± 0.030: not 2 SE better, v12 stays
- black: -0.015 ± 0.030: not 2 SE better, v12 stays

**Stage B: UCB1 results** (mean score ± SE, games)
- white: extension_2_margin_30 0.498 ± 0.021 (492); lmr_after_2_moves 0.490 ± 0.020 (570); current 0.441 ± 0.035 (162); lmr_from_depth_2 0.414 ± 0.043 (110); draw_penalty_50 0.409 ± 0.046 (99); soft_limit_0.6 0.381 ± 0.057 (67)
  best: extension_2_margin_30
- black: soft_limit_0.6 0.479 ± 0.028 (281); current 0.447 ± 0.023 (434); extension_2_margin_30 0.440 ± 0.025 (358); draw_value_50 0.423 ± 0.030 (241); simplify_bonus_4 0.405 ± 0.036 (168); killers_3 0.194 ± 0.082 (18)
  best: soft_limit_0.6

