"""Move generator, network arithmetic and search of the C core."""
import random

import chess
import numpy as np
import pytest

from chess_engine.core import lib, load_net, match, params
from chess_engine.engine import Engine, time_limits

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


@pytest.fixture(scope="module")
def engine():
    with Engine(hash_mb=16) as engine:
        yield engine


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


def test_evaluation_is_the_same_for_both_colours(engine):
    rng = random.Random(1)
    board = chess.Board()
    for _ in range(60):
        assert engine.evaluate(board) == engine.evaluate(board.mirror())
        board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            board.reset()


@pytest.mark.parametrize("fen, best", [
    ("1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1", "d6d1"),              # mate in 3 behind a queen sacrifice
    ("r1b1kb1r/pppp1ppp/5q2/4n3/3KP3/2N3PN/PPP4P/R1BQ1B1R b kq - 0 1", "f8c5"),
    ("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", "g3g6"),
])
def test_tactics(engine, fen, best):
    engine.new_game()
    assert engine.search(chess.Board(fen), nodes=1_500_000).move.uci() == best


@pytest.mark.parametrize("fen, mate", [("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 1), ("8/8/8/8/8/2k5/2q5/K7 w - - 0 1", None)])
def test_mate_scores(engine, fen, mate):
    board = chess.Board(fen)
    if not any(board.legal_moves):
        with pytest.raises(ValueError):
            engine.search(board, depth=3)
        return
    assert engine.search(board, depth=5).info.mate == mate


def test_avoids_repetition_when_winning(engine):
    board = chess.Board("6k1/5ppp/8/8/8/8/1Q3PPP/6K1 w - - 0 1")
    for move in ("b2b3", "g8h8", "b3b2", "h8g8", "b2b3", "g8h8", "b3b2", "h8g8"):
        if board.turn == chess.WHITE:
            assert engine.search(board, nodes=20000).score > 300
        board.push_uci(move)


def test_threads_and_reproducibility():
    board = chess.Board(KIWIPETE)
    with Engine(hash_mb=16) as one:
        first = one.search(board, nodes=100_000)
        one.new_game()
        again = one.search(board, nodes=100_000)
    assert (first.move, first.score, first.nodes) == (again.move, again.score, again.nodes)
    with Engine(hash_mb=16, threads=4) as many:
        assert many.search(board, depth=12).move in board.legal_moves


def test_time_limits_never_exceed_the_clock():
    for remaining in (0.01, 0.1, 1, 5, 60, 3600):
        for increment in (0, 0.1, 10):
            for moves_to_go in (None, 1, 40):
                planned, maximum = time_limits(remaining, increment, moves_to_go)
                assert 0 < planned <= maximum < max(remaining, 0.02)


def test_search_parameters_reach_the_core():
    info = params()
    assert all(low <= value <= high and high > 0 for value, low, high in info.values())
    net = load_net()
    defaults = {name: value for name, (value, _, _) in info.items()}
    plain = match(net, net, 8, nodes=1000, threads=1)
    assert plain == match(net, net, 8, nodes=1000, threads=1, params0=defaults)
    with pytest.raises(ValueError):
        match(net, net, 2, nodes=1000, params0={"asp": 0})
