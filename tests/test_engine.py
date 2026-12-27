"""Move generator, reference searches and move choice of the engine."""
import chess
import pytest

from chess_engine import engine
from chess_engine.match import ENGINE, load_agent, observe

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
ENDGAME = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
PROMOTIONS = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"


def perft(pos, depth):
    """Number of legal move sequences of the given length."""
    if depth == 0:
        return 1
    king = pos[0].find("K")
    total = 0
    for move in engine.gen_moves(pos):
        child = engine.make_move(pos, move)
        square = move[1] if move[0] == king else king
        if not engine.attacked_by_upper(child[0], 119 - square):
            total += perft(child, depth - 1)
    return total


# Published node counts: https://www.chessprogramming.org/Perft_Results
@pytest.mark.parametrize("fen, depth, nodes", [
    (chess.STARTING_FEN, 3, 8902),
    (KIWIPETE, 3, 97862),
    (ENDGAME, 4, 43238),
    (PROMOTIONS, 3, 9467),
])
def test_perft(fen, depth, nodes):
    assert perft(engine.pos_from_fen(fen), depth) == nodes


@pytest.mark.parametrize("fen", [chess.STARTING_FEN, KIWIPETE, ENDGAME])
def test_alphabeta_returns_minimax_value_with_fewer_nodes(fen):
    full, pruned = engine.minimax(fen, 2), engine.alphabeta(fen, 2)
    assert pruned["value"] == full["value"]
    assert pruned["nodes"] < full["nodes"]


@pytest.mark.parametrize("fen", [chess.STARTING_FEN, KIWIPETE, PROMOTIONS])
def test_evaluation_is_symmetric(fen):
    board = chess.Board(fen)
    assert engine.evaluate(board.fen()) == -engine.evaluate(board.mirror().fen())


@pytest.mark.parametrize("fen, mate", [
    ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),
    ("r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
])
def test_finds_mate_in_one(fen, mate):
    board = chess.Board(fen)
    clock = {chess.WHITE: 5.0, chess.BLACK: 5.0}
    assert load_agent(ENGINE).act(observe(board, clock))["move"] == mate
