"""Chess agent v1 (baseline).

Material-only evaluation and a fixed depth-2 alpha-beta search with no move ordering and no
transposition table. When the clock is nearly empty it plays the first legal move.
"""
import chess

# Constants and learned parameters
MATE_SCORE = 100000
INFINITY = 10 ** 9
PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
SEARCH_DEPTH = 2
PANIC_TIME_S = 0.6


# Decision
def act(observation):
    """Choose a legal move, falling back to the first legal move on any error."""
    try:
        move = decide(observation)
        if move in observation["legal_moves"]:
            return {"move": move}
    except Exception:
        pass
    return {"move": observation["legal_moves"][0]}


def decide(observation):
    """Pick the move with the best fixed-depth alpha-beta score."""
    legal_moves = observation["legal_moves"]
    if len(legal_moves) == 1 or float(observation["time_remaining_s"]) < PANIC_TIME_S:
        return legal_moves[0]
    board = chess.Board(observation["fen"])
    sign = 1 if board.turn == chess.WHITE else -1
    best_move, best_score = legal_moves[0], -INFINITY
    for uci in legal_moves:
        board.push_uci(uci)
        score = sign * search(board, SEARCH_DEPTH - 1, -INFINITY, INFINITY)
        board.pop()
        if score > best_score:
            best_move, best_score = uci, score
    return best_move


# Strategy helpers
def material(board):
    """Material balance from White's point of view."""
    score = 0
    for piece_type, value in PIECE_VALUES.items():
        score += value * (len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK)))
    return score


def terminal_score(board):
    """Score of a finished game from White's point of view, or None if the game goes on."""
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
    if board.is_game_over() or board.halfmove_clock >= 100:
        return 0
    return None


def search(board, depth, alpha, beta, counter=None):
    """Minimax with alpha-beta pruning from White's point of view."""
    if counter is not None:
        counter["nodes"] += 1
    final = terminal_score(board)
    if final is not None:
        return final
    if depth == 0:
        return material(board)
    if board.turn == chess.WHITE:
        value = -INFINITY
        for move in list(board.legal_moves):
            board.push(move)
            value = max(value, search(board, depth - 1, alpha, beta, counter))
            board.pop()
            alpha = max(alpha, value)
            if alpha >= beta:
                break
    else:
        value = INFINITY
        for move in list(board.legal_moves):
            board.push(move)
            value = min(value, search(board, depth - 1, alpha, beta, counter))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
    return value


# Textbook functions
def evaluate(fen):
    """Material score from White's point of view (mate is large, draws are 0)."""
    board = chess.Board(fen)
    final = terminal_score(board)
    return float(final if final is not None else material(board))


def minimax(fen, depth):
    """Plain minimax to a fixed depth. Returns the value and the number of positions visited."""
    board = chess.Board(fen)
    counter = {"nodes": 0}

    def plain(remaining):
        counter["nodes"] += 1
        final = terminal_score(board)
        if final is not None:
            return final
        if remaining == 0:
            return material(board)
        values = []
        for move in list(board.legal_moves):
            board.push(move)
            values.append(plain(remaining - 1))
            board.pop()
        return max(values) if board.turn == chess.WHITE else min(values)

    value = plain(depth)
    return {"value": float(value), "nodes": counter["nodes"]}


def alphabeta(fen, depth):
    """Minimax with alpha-beta pruning: same value, fewer positions visited."""
    board = chess.Board(fen)
    counter = {"nodes": 0}
    value = search(board, depth, -INFINITY, INFINITY, counter)
    return {"value": float(value), "nodes": counter["nodes"]}
