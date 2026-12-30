# Architecture

Everything that plays is in `src/chess_engine/engine.py`. It is one self-contained file, so any version can be loaded and matched against any other.

A move goes through these steps: `act` reads the clock, `_choose` converts the FEN to the engine's board, `_time_budget` sets the time limits, `Search.root` searches, and the best move is returned in UCI notation. If anything fails, the first legal move is played, because an error would lose the game.

## Board

The board is a string of 120 characters, always seen from the side to move. After every move it is reversed and its upper and lower case are swapped, so one move generator serves both colours. The idea of the rotated string board comes from the open-source engine [Sunfish](https://github.com/thomasahle/sunfish). The border around the 64 squares saves bounds checks.

Material and piece-square scores are updated with each move, so they need no recomputation at the leaves.

## Search

`Search.root` runs iterative deepening: depth 1, 2, 3 and so on until the time is up. Each iteration sorts the moves for the next one. `Search.search` is a negamax alpha-beta search with principal variation search: the first move gets the full window, later moves a minimal one, and they are searched again only if they turn out better than expected.

Alpha-beta prunes most when the best move comes first. `Search._ordered` therefore tries moves in this order:

1. the best move stored in the transposition table
2. captures, most valuable victim and least valuable attacker first
3. queen promotions
4. killer moves (quiet moves that caused a cutoff at the same ply)
5. other quiet moves by history score

Checks are searched one ply deeper. Leaves go to the quiescence search `Search.qsearch`, which continues with captures and queen promotions until the position is quiet.

## Pruning

Alpha-beta pruning is exact: it returns the minimax value. The other techniques are bets. They can miss something, but the time they save buys extra depth.

| Technique | Idea | When it applies |
|---|---|---|
| Alpha-beta | The opponent would never allow this line, so its details do not matter | always |
| Mate distance | A shorter mate is already known | always |
| Null move | If passing the turn still leaves us above beta, a real move will too | depth 2 and up, 2 plies shallower (3 from depth 6); not with only king and pawns, where passing can be the best move (zugzwang) |
| Reverse futility | The static score is so far above beta that the opponent will not catch up | depth 1 to 3, margin 110 centipawns per ply |
| Futility | The static score is so far below alpha that a quiet move will not help | depth 1 to 2, margin 120 centipawns per ply |
| Late move pruning | Moves sorted far back are rarely the best | quiet moves after the 6th, 11th or 18th at depth 1, 2 or 3 |
| Delta pruning | Even winning this piece does not reach alpha | quiescence search, margin 200 centipawns |
| Losing captures | A valuable piece takes a cheaper, defended one | quiescence search |

Late move reductions belong to the same family: from depth 3, quiet moves after the third are searched one ply shallower, after the eighth two plies (one less on the principal variation). If a reduced move beats alpha, it is searched again at full depth.

Null-move, futility, reverse futility and late move pruning are switched off in check and on the principal variation. Futility and late move pruning never drop a move that gives check.

## Evaluation

`evaluate_pos` returns centipawns from the side to move's point of view. Each piece has a middlegame and an endgame value, blended by the material left on the board. Added to that are pawn structure (doubled, isolated and passed pawns, cached per pawn placement), king shelter, rooks on open and half-open files, the bishop pair and a tempo bonus. `endgame_adjust` scales down endgames the stronger side cannot win and drives the losing king to the edge in won ones.

Repetitions and the fifty-move rule count as slightly bad (20 centipawns), so the engine avoids draws in level positions. If the opponent is almost out of time, the penalty rises to 80.

## Clock

`_time_budget` keeps 0.5 s in reserve and plans 1/26 of the rest for each move. No new depth starts after half of that; a running search is aborted at 2.5 times the target, and never uses more than 20 % of the usable time. The engine also compares the time it was charged with the time it measured itself and plans for the difference.

## Textbook functions

`evaluate`, `minimax` and `alphabeta` take a FEN string and use python-chess. They show what alpha-beta saves and do not choose moves in a game.

## The C core

`src/chess_engine/core` is the base of the next engine. So far it contains the board, the move generator and the evaluation, and the current engine does not use it.

### Bitboards

Each piece type and each colour is a 64-bit integer. Sliding pieces look up their attacks in magic bitboard tables, which are built at start-up. Moves are generated only if they answer a check, and `legal` sorts out pinned pieces. A move copies the position instead of undoing it later, which keeps the code short.

### Evaluation network

The network is an NNUE (efficiently updatable neural network):

```
768 inputs (piece, square)  ->  256 neurons  (own view)       \
                                                                ->  1 of 8 outputs, by number of pieces
768 inputs                  ->  256 neurons  (opponent's view) /
```

- *Incremental:* a move changes two to four inputs, so the first layer is adjusted and not recomputed. The update is postponed until a position is really evaluated.
- *Mirrored:* the board is flipped so that the own king is always on files a to d. The network sees every pattern twice as often.
- *Integer arithmetic:* weights are 16-bit integers, which the compiler turns into vector instructions. The activation is a squared clipped ReLU.

It was trained only on games the engine played against itself. The first round of games used the hand-set evaluation, which is still in `nnue.h`.
