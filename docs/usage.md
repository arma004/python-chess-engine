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
.venv/bin/python -m chess_engine.play --colour black
```

Enter moves as `Nf3` or `g1f3`; `quit` ends the game. The engine plans each move as if it had `--clock` seconds left for the whole game (default 5). Give it more to make it think longer:

```sh
.venv/bin/python -m chess_engine.play --clock 60
```

## Let two agents play

```sh
.venv/bin/python -m chess_engine.match variants/variant_c.py --games 4
.venv/bin/python -m chess_engine.match versions/chess_agent_v1.py --agent versions/chess_agent_v8.py
```

Colours alternate, and every game starts from the initial position. A few games say little about strength, see [testing](testing.md#comparing-versions).

## Use it from code

```python
import chess
from chess_engine import engine

board = chess.Board()
answer = engine.act({
    "fen": board.fen(),
    "history": [],                 # moves so far, UCI
    "legal_moves": [m.uci() for m in board.legal_moves],
    "ply": 0,
    "time_remaining_s": 5.0,       # for the rest of the game
})
print(answer["move"])
```

`engine.evaluate(fen)` returns the static score in centipawns, positive if White is better. `engine.minimax(fen, depth)` and `engine.alphabeta(fen, depth)` return the value and the number of nodes visited.

The engine keeps its transposition table and clock statistics between calls. For several games in one process, load a fresh copy per game with `chess_engine.match.load_agent`.
