# Paired tests, v13 to v16

Raw log of the acceptance tests. Candidate and baseline play the same openings against the same opponents; the difference is given with its standard error.
**Gate v13_all_white (white)**: paired difference +0.043 ± 0.041 over 200 tasks
- candidate: 200 games W/D/L 96/25/79, score 0.542, incidents 0, clock left min 0.28 s, avg 1.86 s
- baseline: 200 games W/D/L 91/18/91, score 0.500, incidents 0, clock left min 0.29 s, avg 1.72 s

**Gate v13_all_black (black)**: paired difference +0.095 ± 0.042 over 200 tasks
- candidate: 200 games W/D/L 91/27/82, score 0.522, incidents 0, clock left min 0.19 s, avg 1.62 s
- baseline: 200 games W/D/L 76/19/105, score 0.427, incidents 0, clock left min 0.19 s, avg 1.61 s

**Compare v13_all result**: white: +0.043 ± 0.041 -> BETTER (>= 1 SE); black: +0.095 ± 0.042 -> BETTER (>= 1 SE)

**Gate v13b_white (white)**: paired difference +0.077 ± 0.038 over 200 tasks
- candidate: 200 games W/D/L 98/17/85, score 0.532, incidents 0, clock left min 0.27 s, avg 1.83 s
- baseline: 200 games W/D/L 78/26/96, score 0.455, incidents 0, clock left min 0.24 s, avg 1.71 s

**Gate v13b_black (black)**: paired difference +0.003 ± 0.038 over 200 tasks
- candidate: 200 games W/D/L 98/22/80, score 0.545, incidents 0, clock left min 0.24 s, avg 1.75 s
- baseline: 200 games W/D/L 98/21/81, score 0.542, incidents 0, clock left min 0.28 s, avg 1.80 s

**Compare v13b result**: white: +0.077 ± 0.038 -> BETTER (>= 1 SE); black: +0.003 ± 0.038 -> not better

**Gate v13d_white (white)**: paired difference -0.003 ± 0.037 over 200 tasks
- candidate: 200 games W/D/L 97/13/90, score 0.517, incidents 0, clock left min 0.23 s, avg 1.65 s
- baseline: 200 games W/D/L 91/26/83, score 0.520, incidents 0, clock left min 0.20 s, avg 1.77 s

**Gate v13d_black (black)**: paired difference -0.033 ± 0.034 over 200 tasks
- candidate: 200 games W/D/L 90/22/88, score 0.505, incidents 0, clock left min 0.21 s, avg 1.75 s
- baseline: 200 games W/D/L 96/23/81, score 0.537, incidents 0, clock left min 0.30 s, avg 1.78 s

**Compare v13d result**: white: -0.003 ± 0.037 -> not better; black: -0.033 ± 0.034 -> not better

**Gate v13c_book_white (white)**: paired difference +0.040 ± 0.042 over 200 tasks
- candidate: 200 games W/D/L 112/7/81, score 0.578, incidents 0, clock left min 0.33 s, avg 1.61 s
- baseline: 200 games W/D/L 96/23/81, score 0.537, incidents 0, clock left min 0.20 s, avg 1.60 s

**Gate v13c_book_black (black)**: paired difference -0.223 ± 0.045 over 200 tasks
- candidate: 200 games W/D/L 95/10/95, score 0.500, incidents 0, clock left min 0.35 s, avg 1.53 s
- baseline: 200 games W/D/L 132/25/43, score 0.723, incidents 0, clock left min 0.23 s, avg 1.58 s

**Compare v13c_book result**: white: +0.040 ± 0.042 -> not better; black: -0.223 ± 0.045 -> not better

**Gate v14_book_variant_c_white (white)**: paired difference +0.052 ± 0.033 over 200 tasks
- candidate: 200 games W/D/L 140/10/50, score 0.725, incidents 0, clock left min 0.23 s, avg 1.80 s
- baseline: 200 games W/D/L 126/17/57, score 0.672, incidents 0, clock left min 0.21 s, avg 1.59 s

**Gate v14_book_variant_c_black (black)**: paired difference -0.247 ± 0.045 over 200 tasks
- candidate: 200 games W/D/L 84/11/105, score 0.448, incidents 0, clock left min 0.31 s, avg 1.61 s
- baseline: 200 games W/D/L 124/30/46, score 0.695, incidents 0, clock left min 0.20 s, avg 1.61 s

**Compare v14_book_variant_c result**: white: +0.052 ± 0.033 -> BETTER (>= 1 SE); black: -0.247 ± 0.045 -> not better

**Gate v16_petrov_black (black)**: paired difference +0.020 ± 0.041 over 200 tasks
- candidate: 200 games W/D/L 88/24/88, score 0.500, incidents 0, clock left min 0.19 s, avg 1.57 s
- baseline: 200 games W/D/L 87/18/95, score 0.480, incidents 0, clock left min 0.21 s, avg 1.48 s

**Compare v16_petrov result**: black: +0.020 ± 0.041 -> not better

**Gate v16_vs_v15_neutral_white (white)**: paired difference +0.113 ± 0.038 over 200 tasks
- candidate: 200 games W/D/L 117/11/72, score 0.613, incidents 0, clock left min 0.31 s, avg 1.67 s
- baseline: 200 games W/D/L 92/16/92, score 0.500, incidents 0, clock left min 0.21 s, avg 1.92 s

**Gate v16_vs_v15_neutral_black (black)**: paired difference +0.113 ± 0.043 over 200 tasks
- candidate: 200 games W/D/L 121/20/59, score 0.655, incidents 0, clock left min 0.29 s, avg 1.69 s
- baseline: 200 games W/D/L 100/17/83, score 0.542, incidents 0, clock left min 0.20 s, avg 2.05 s

**Compare v16_vs_v15_neutral result**: white: +0.113 ± 0.038 -> BETTER (>= 1 SE); black: +0.113 ± 0.043 -> BETTER (>= 1 SE)

