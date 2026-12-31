"""The engine: a C search core with a neural evaluation, driven from Python."""
import ctypes as c
import os
from dataclasses import dataclass

import chess

from chess_engine.core import INFO, lib, load_net, NET_PATH

MATE, MATE_BOUND = 31000, 31000 - 256
MOVES_TO_GO = 22       # share of the remaining clock planned for one move
OVERHEAD_S = 0.01      # kept back on every move for communication


@dataclass
class Info:
    """One finished iteration of the search. score is in centipawns for the side to move."""
    depth: int
    seldepth: int
    score: int
    nodes: int
    seconds: float
    pv: list[str]

    @property
    def mate(self):
        """Moves until mate (negative: being mated), or None."""
        if abs(self.score) < MATE_BOUND:
            return None
        moves = (MATE - abs(self.score) + 1) // 2
        return moves if self.score > 0 else -moves


@dataclass
class Result:
    move: chess.Move
    score: int
    depth: int
    nodes: int
    info: Info | None


def time_limits(remaining, increment=0.0, moves_to_go=None):
    """(planned, maximum) seconds for one move, given the clock."""
    usable = max(remaining - 2 * OVERHEAD_S, 0.001)
    planned = usable / min(moves_to_go or MOVES_TO_GO, MOVES_TO_GO) + 0.75 * increment
    maximum = min(5 * planned, 0.3 * usable if moves_to_go != 1 else 0.9 * usable)
    return min(planned, maximum), maximum


class Engine:
    """Keeps a hash table and move statistics between searches; call new_game() between games."""

    def __init__(self, hash_mb=64, threads=1, net=NET_PATH):
        self._engine = None
        self._net = load_net(net)
        self.configure(hash_mb, threads)

    def configure(self, hash_mb, threads):
        self.close()
        self._engine = lib.engine_new(hash_mb, threads, self._net)
        if not self._engine:
            raise MemoryError("could not allocate the engine")

    def close(self):
        if self._engine:
            lib.engine_free(self._engine)
            self._engine = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()

    def new_game(self):
        lib.engine_new_game(self._engine)

    def stop(self):
        """Ends a running search early; safe to call from another thread."""
        lib.engine_stop(self._engine)

    def evaluate(self, board):
        """Static evaluation in centipawns for the side to move, without any search."""
        return lib.core_eval(self._net, board.fen().encode())

    def search(self, board, *, planned=0.0, maximum=0.0, nodes=0, depth=0, on_info=None):
        """Search until a limit is reached. Without any limit it runs until stop()."""
        last = None

        def info(depth, seldepth, score, nodes, seconds, pv):
            nonlocal last
            last = Info(depth, seldepth, score, nodes, seconds, pv.decode().split())
            if on_info:
                on_info(last)

        move = c.create_string_buffer(8)
        score, reached, total = c.c_int(), c.c_int(), c.c_uint64()
        found = lib.engine_search(self._engine, board.root().fen().encode(),
                                  " ".join(m.uci() for m in board.move_stack).encode(),
                                  planned, maximum, nodes, depth, INFO(info), move, score, reached, total)
        if not found:
            raise ValueError("no legal move in this position")
        return Result(chess.Move.from_uci(move.value.decode()), score.value, reached.value, total.value, last)


_playing = None


def act(observation):
    """Agent interface of chess_engine.match: choose a move on the clock of the whole game."""
    global _playing
    if _playing is None:
        _playing = Engine(threads=int(os.environ.get("ENGINE_THREADS", 1)))
    board = chess.Board()
    for move in observation.get("history") or ():
        board.push_uci(move)
    if board.fen() != observation["fen"]:
        board = chess.Board(observation["fen"])
    planned, maximum = time_limits(observation["time_remaining_s"])
    return {"move": _playing.search(board, planned=planned, maximum=maximum).move.uci()}
