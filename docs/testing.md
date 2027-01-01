# Testing

```sh
.venv/bin/python -m pytest
```

| Test | What it checks |
|---|---|
| Perft | The move generator finds the published number of positions, up to 15.8 million, including castling, en passant and promotions |
| Network | The incremental evaluation equals a fresh one in random games, and hash keys match; same score for both colours |
| Search | Tactics, mate scores, no repetition in won positions, identical results on one thread for identical searches |
| UCI | A real conversation with the process: options, clock, stop, positions without legal moves |
| Browser board | Page, pieces, rules, answers of the agents, and that illegal requests are refused |
| Full games | Against v16 on a five-second clock, with no timeout and no illegal move |

The full games run in real time, so a heavily loaded machine can make them fail.

## Measuring strength

Every opening is played with both colours, and the error is computed from these pairs. With 1,000 games it is still about ± 20 Elo, so small changes need many more games.

The older versions were compared in paired tests; the log is in [reports/paired_tests_v13_to_v16.md](../reports/paired_tests_v13_to_v16.md).
