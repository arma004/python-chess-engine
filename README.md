# python-chess-engine

Chess engine in pure Python that plays a whole game on a five-second clock, using alpha-beta search, heavy pruning and reinforcement learning experiments.

| | |
|---|---|
| [⚙️ Architecture](docs/architecture.md) | Board, search, every pruning technique, evaluation and clock |
| [🎓 Reinforcement learning](docs/reinforcement_learning.md) | TD learning of the evaluation, UCB1 tuning, and what came of both |
| [🧠 Technical decisions](docs/decisions.md) | From v1 to v16: what was tried, what it measured, what was rejected |
| [📖 Usage guide](docs/usage.md) | Playing, running matches, using the engine from code |
| [🧪 Testing](docs/testing.md) | What the tests check and how versions are compared |

## Description

Each player gets **five seconds for the entire game**, in Python, so the hard part is deciding what not to search. A late answer loses the game.

## Techniques

**Search**
- Iterative deepening with negamax alpha-beta and principal variation search
- Transposition table, killer moves and history heuristic for move ordering
- Quiescence search, so positions are only judged once the captures are over

**Pruning**
- *Alpha-beta pruning* skips moves that cannot change the result. In a busy middlegame position at depth 3 it visits 3,174 nodes where plain minimax visits 99,950, for the same value.
- *Null-move, reverse futility, futility and late move pruning* drop lines that are very unlikely to matter
- *Delta pruning* does the same for hopeless captures in the quiescence search
- *Late move reductions* search unpromising moves less deeply first

**Reinforcement learning**
- *Temporal-difference learning* of the evaluation weights, from about 9,000 training games against Stockfish, rival variants and the engine itself
- *UCB1*, a multi-armed bandit algorithm, to spend test games on the most promising settings
- The learned weights did not beat the hand-set ones in a strict paired test, so **the final engine plays with hand-set weights**. [The write-up](docs/reinforcement_learning.md) shows the numbers and the likely reason.

**Evaluation**
- Material and piece-square tables blended between middlegame and endgame, pawn structure, passed pawns, king shelter, rooks on open files, bishop pair, endgame knowledge

## Results

| Match-up | Games | Score |
|---|---|---|
| v12 against the baseline v1 | 40 | 40 wins, 0 draws, 0 losses |
| v16 (this engine) against a pool of Stockfish levels and variants A and C, as White | 200 | 0.613 (v15 in the same games: 0.500) |
| The same as Black | 200 | 0.655 (v15: 0.542) |

A win counts 1, a draw 0.5. Every game was played with five seconds per player.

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

Or watch it play the very first version:

```sh
.venv/bin/python -m chess_engine.match versions/chess_agent_v1.py
```

## Technologies

- Python; the search itself uses only the standard library
- C11 for the new core with bitboards and a neural network, called through ctypes. The engine does not use it yet
- [python-chess](https://python-chess.readthedocs.io) for the rules in matches and for the textbook `minimax` and `alphabeta`
- pytest

## Project structure

```
play_match.py   play in the browser, or let two agents play each other
src/chess_engine/
  engine.py     the engine (v16), one self-contained file
  match.py      lets two agent files play each other on a clock
  core/         C core in progress: bitboards, move generation and neural evaluation
  play.py       play against the engine in the terminal
versions/       v1 to v15, the development line before the current engine
variants/       variants A and C, developed in parallel as rivals (variant B became v16)
reports/        raw logs of the training runs and paired tests
tests/          move generator, search, browser board and full games
docs/           architecture, reinforcement learning, decisions, usage, testing
```

## Contributing

- Open an issue before starting work; one issue per deliverable.
- Branches: `<type>-#<issue-id>`, e.g. `feature-#12` or `fix-#7`. Changes reach `main` through a pull request.
- Commits: `<type>-#<issue-id>: <imperative summary>`.
- File names use underscores, git names use hyphens.
- Add a line to `CHANGELOG.md` in the same pull request.

## License

[MIT](LICENSE)
