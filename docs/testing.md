# Testing

```sh
.venv/bin/python -m pytest
```

| Test | What it checks |
|---|---|
| Perft | The move generator finds exactly the published number of positions for four standard test positions, including castling, en passant and promotions |
| C core | The same count for five positions, up to 15.8 million |
| Network | The incremental evaluation equals a fresh one in random games, and hash keys match; same score for both colours |
| Alpha-beta | Same value as minimax, fewer nodes |
| Evaluation | Mirroring the position flips the sign of the score |
| Mate in one | Found with both colours |
| Browser board | Page, pieces, rules, answers of the agents, and that illegal requests are refused |
| Full games | Against v1 on a five-second clock, with no timeout and no illegal move |

The full games run in real time, so a heavily loaded machine can make them fail.

## Comparing versions

A single match proves little: with 100 games, the standard error of the score is up to 0.05. The published comparisons therefore used 200 to 400 paired tasks per colour, with varied openings. Their log is in [reports/paired_tests_v13_to_v16.md](../reports/paired_tests_v13_to_v16.md). `chess_engine.match` is a simple runner for quick checks and does not reproduce that setup.
