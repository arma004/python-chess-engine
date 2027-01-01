# Usage guide

Commands assume the installation from the [README](../README.md#quick-start) and are run from the repo root.

## Play in the browser

```sh
.venv/bin/python play_match.py
```

A board opens at `http://127.0.0.1:8000`; `--port` picks another port. Choose a player for each colour and press *New game*:

- **You against the engine:** click a piece, then its target square. *Take back* returns to your previous move.
- **An easier opponent:** *Version 1* looks only two moves deep; higher numbers play better.
- **Watch a match:** choose an agent for both colours.

The thinking time is approximate, because every version divides its clock in its own way. The server is only reachable from this computer.

## Play in the terminal

```sh
.venv/bin/python -m chess_engine.play --colour black --seconds 0.5
```

Enter moves as `Nf3` or `g1f3`; `quit` ends the game. The engine shows its score in pawns, positive if it is better. `--fen` starts from another position.

## Use it in a chess GUI

Add `.venv/bin/chess-engine` as a UCI engine. Options:

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 64 | Size of the transposition table in MB |
| `Threads` | 1 | Search threads. Best value: the number of fast cores |

## Let two agents play

```sh
.venv/bin/python -m chess_engine.match versions/chess_agent_v16.py --games 4 --random-plies 6
.venv/bin/python -m chess_engine.match versions/chess_agent_v1.py --agent versions/chess_agent_v8.py
```

Colours alternate. Without `--random-plies`, every game starts from the initial position and games repeat themselves.

## Use it from code

```python
import chess
from chess_engine.engine import Engine

board = chess.Board()
with Engine(hash_mb=64, threads=1) as engine:
    result = engine.search(board, maximum=0.5)
    print(result.move, result.score, result.depth)
    print(engine.evaluate(board))
```

Limits can be combined: `maximum` (seconds), `planned` (seconds, stops early if the move is clear), `nodes` and `depth`. Scores are centipawns for the side to move; `result.info.mate` holds the distance to a forced mate. Moves on the board's move stack count for repetitions.
