# Architecture

The search runs in C because it has to visit millions of positions per second. Everything that is not speed-critical (UCI, clock, matches, training) is Python and calls the core through ctypes.

```
            play_match.py
                  |
play.py   uci.py   match.py        training/
     \      |      /                   |
        engine.py                      |
            |                          |
      core/__init__.py  (ctypes)  -----+
            |
         core.c      searches, self-play and matches on many threads
         search.h    principal variation search
         nnue.h      neural and hand-set evaluation
         board.h     bitboards, move generation, exchange evaluation
```

## Board

Each piece type and each colour is a 64-bit integer. Sliding pieces look up their attacks in magic bitboard tables, which are built at start-up. Moves are generated only if they answer a check, and `legal` sorts out pinned pieces. A move copies the position instead of undoing it later, which keeps the code short.

## Evaluation network

The network is an NNUE (efficiently updatable neural network):

```
768 inputs (piece, square)  ->  256 neurons  (own view)       \
                                                                ->  1 of 8 outputs, by number of pieces
768 inputs                  ->  256 neurons  (opponent's view) /
```

- *Incremental:* a move changes two to four inputs, so the first layer is adjusted and not recomputed. The update is postponed until a position is really evaluated.
- *Mirrored:* the board is flipped so that the own king is always on files a to d. The network sees every pattern twice as often.
- *Integer arithmetic:* weights are 16-bit integers, which the compiler turns into vector instructions. The activation is a squared clipped ReLU.

Before the value is used, it moves towards zero as the fifty-move counter grows. A correction history adds what recent searches showed about similar pawn structures and piece placements.

## Search

`think` runs iterative deepening with aspiration windows. `search` is a principal variation search, and `qsearch` resolves captures at the leaves. With several threads, all search the same position and share the transposition table (Lazy SMP).

### Pruning

Alpha-beta pruning and mate distance pruning are exact. The rest are bets that a line is not worth its time.

| Technique | Idea |
|---|---|
| Reverse futility | Far above beta at low depth: the opponent will not catch up |
| Razoring | Far below alpha at low depth: only captures could help, so check just those |
| Null move | If passing still beats beta, a real move will too. Not in pawn endgames, where passing can be best |
| ProbCut | A good capture that beats a raised beta in a shallow search will beat beta in a deep one |
| Late move pruning | After enough quiet moves at low depth, the rest are skipped |
| Futility | Quiet moves cannot lift a position that is too far below alpha |
| History pruning | Skips quiet moves that have failed in similar places |
| SEE pruning | Skips moves that lose too much in the exchange on their target square |

### Reductions and extensions

- *Late move reductions:* later moves are searched less deeply, depending on depth, move number, history and whether the position is improving. If one surprises, it is searched again.
- *Singular extension:* if the table move is much better than all others, it is searched deeper. If several moves beat beta, the node is cut at once.
- *Internal iterative reduction:* without a table move, the node is searched one ply less.

### Move ordering

Table move, good captures (victim value plus capture history), killer moves, countermove, quiet moves by history, losing captures. Quiet histories cover the move itself and its combination with the moves one, two and four plies earlier.

### What each technique is worth

The engine against itself with one technique switched off, 800 games each at 8,000 nodes per move, ± is the 95 % interval:

| Technique | Elo |
|---|---|
| Late move reductions | +79 ± 19 |
| Late move pruning | +73 ± 19 |
| Singular extension | +64 ± 19 |
| SEE pruning | +52 ± 19 |
| Reverse futility | +50 ± 18 |
| Futility and razoring | +34 ± 19 |
| Continuation history | +29 ± 18 |
| Correction history | +28 ± 18 |
| Null move | −4 ± 19 |
| ProbCut | −6 ± 19 |

Null move and ProbCut were also tested at 60,000 nodes per move (500 games each) and stayed neutral: +3 ± 20 and −1 ± 20. The other techniques seem to cover what they usually gain. They are kept because they cost nothing and may help in longer searches.

## Clock

`time_limits` in `engine.py` plans 1/22 of the remaining time per move plus most of the increment, and sets a hard maximum. The search stops earlier if the best move is stable and takes most of the effort, and later if the score drops.
