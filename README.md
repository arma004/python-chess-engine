# python-chess-engine

Chess engine that taught itself to evaluate positions: a neural network learned from self-play, a fast search core in C, and everything else in Python.

| | |
|---|---|
| [⚙️ Architecture](docs/architecture.md) | Board, network, search and every pruning technique |
| [🎓 Reinforcement learning](docs/reinforcement_learning.md) | How the network learned from self-play, and the earlier attempts that failed |
| [🧠 Technical decisions](docs/decisions.md) | From v1 to v17: what was tried, what it measured, what was rejected |
| [📖 Usage guide](docs/usage.md) | Playing, chess GUIs, matches, using the engine from code |
| [🧪 Testing](docs/testing.md) | What the tests check and how strength is measured |

## Description

The project started as a pure Python engine that had to play a whole game in five seconds. Sixteen versions later its hand-written evaluation had reached its limit. Version 17 replaces it with a small neural network that learned chess from the engine's own games, on a laptop, without any human games or another engine's evaluations.

## Strength

| Opponent | Games | Wins / draws / losses |
|---|---|---|
| v16, the best pure Python version (5 s per game) | 30 | 29 / 1 / 0 |
| Stockfish 2800 (10 s + 0.1 s) | 60 | 47 / 11 / 2 |
| Stockfish 3000 | 60 | 36 / 13 / 11 |
| Stockfish 3190, its highest limited level | 60 | 26 / 16 / 18 |
| Stockfish at full strength | 20 | 0 / 4 / 16 |

That puts it at roughly 3150 to 3250 on the scale of Stockfish's `UCI_Elo` option. The scale is calibrated for longer games and is not a human or FIDE rating. All games used one thread per engine.

## Techniques

**Reinforcement learning**
- The engine plays itself, and a network learns to predict the search result and the outcome of the game. The better network then plays the next round.
- Four rounds and 45 million positions gained several hundred Elo over the hand-set evaluation
- 31 search parameters were tuned by self-play with SPSA

**Pruning and selectivity**
- Alpha-beta with principal variation search, aspiration windows and a shared transposition table
- Null-move, reverse futility, futility, razoring, late move, history and SEE pruning, ProbCut
- Late move reductions and singular extensions

**Move ordering**
- Capture, butterfly, countermove and continuation histories, killer moves, static exchange evaluation

**Speed**
- Bitboards with magic move generation, a network that is updated incrementally with every move, Lazy SMP on several threads: about 3.4 million positions per second on one core of an Apple M3

## Quick start

Needs Python 3.10 or newer and a C compiler (Xcode command line tools, GCC or Clang).

```sh
git clone https://github.com/arma004/python-chess-engine.git
cd python-chess-engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
.venv/bin/python play_match.py
```

This opens a board in the browser. Pick who plays White and Black: you, the engine, or any earlier version.

For a chess GUI such as Cute Chess or Arena, add `.venv/bin/chess-engine` as a UCI engine.

## Technologies

- C11 for the search core, called through ctypes
- Python 3.10 or newer for UCI, matches, training and tests
- PyTorch for training the network (not needed to play)
- [python-chess](https://python-chess.readthedocs.io) for the rules outside the search
- pytest

## Project structure

```
play_match.py     play in the browser, or let two agents play each other
src/chess_engine/
  core/           board.h, nnue.h, search.h and core.c, plus the trained network net.bin
  engine.py       Python interface to the core
  uci.py          UCI protocol for chess GUIs
  play.py         play in the terminal
  match.py        lets two agent files play each other on a clock
training/         self-play, network training, parameter tuning, strength tests
versions/         v1 to v16, the pure Python line
variants/         variants A and C, rivals of the Python line (variant B became v16)
reports/          raw logs of the experiments up to v16
tests/            move generator, network, search, UCI, browser board and full games
docs/             architecture, reinforcement learning, decisions, usage, testing
```

## Contributing

- Open an issue before starting work; one issue per deliverable.
- Branches: `<type>-#<issue-id>`, e.g. `feature-#12` or `fix-#7`. Changes reach `main` through a pull request.
- Commits: `<type>-#<issue-id>: <imperative summary>`.
- File names use underscores, git names use hyphens.
- Add a line to `CHANGELOG.md` in the same pull request.

## License

[MIT](LICENSE)
