"""Move generator and network arithmetic of the C core."""
import random

import chess
import numpy as np
import pytest

from chess_engine.core import lib, load_net

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


# Published node counts: https://www.chessprogramming.org/Perft_Results
@pytest.mark.parametrize("fen, depth, nodes", [
    (chess.STARTING_FEN, 5, 4865609),
    (KIWIPETE, 4, 4085603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487),
])
def test_perft(fen, depth, nodes):
    assert lib.core_perft(fen.encode(), depth) == nodes


def test_incremental_network_matches_fresh_evaluation():
    assert lib.core_selftest(load_net(), 200, 7) == 0
    noise = np.random.default_rng(0).integers(-60, 60, lib.net_bytes() // 2, dtype=np.int16).tobytes()
    assert lib.core_selftest(noise, 200, 7) == 0


@pytest.mark.parametrize("net", [load_net(), None], ids=["network", "hand-set"])
def test_evaluation_is_the_same_for_both_colours(net):
    rng = random.Random(1)
    board = chess.Board()
    for _ in range(60):
        assert lib.core_eval(net, board.fen().encode()) == lib.core_eval(net, board.mirror().fen().encode())
        board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            board.reset()
