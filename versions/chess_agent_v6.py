"""Chess agent v6.

Alpha-beta search in negamax form with iterative deepening, move ordering (MVV-LVA), a
transposition table and a quiescence search over captures at the leaves. Positions are scored by a weighted linear evaluation: material, piece-square
tables, bishop pair and pawn structure. Each move gets a share of the remaining clock, and draws
are scored with contempt so we avoid them when ahead and seek them when behind.
"""
import time

import chess
import chess.polyglot

# Constants and learned parameters
MATE_SCORE = 100000
MATE_THRESHOLD = MATE_SCORE - 1000
INFINITY = 10 ** 9

PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
BISHOP_PAIR_BONUS = 30
DOUBLED_PAWN_PENALTY = 15
ISOLATED_PAWN_PENALTY = 15
PASSED_PAWN_BONUS = [0, 5, 10, 20, 35, 60, 100, 0]  # indexed by ranks advanced from the pawn's own side
FULL_PHASE_MATERIAL = 6200  # knights, bishops, rooks and queens of both sides at the start

CONTEMPT = 25
CONTEMPT_MARGIN = 150
TIME_RESERVE_S = 0.5
TIME_BASE_MOVES = 60  # expected moves left at the start of the game
TIME_MIN_MOVES = 25  # never plan for fewer moves than this
SOFT_LIMIT_SHARE = 0.5  # do not start a new depth after this share of the budget
TIME_EXTENSION_FACTOR = 3  # a critical move may use up to this many budgets
SCORE_DROP_MARGIN = 50  # the best move counts as critical when its score drops by more than this
PANIC_TIME_S = 0.6
EMERGENCY_TIME_S = 0.25
PANIC_BUDGET_S = 0.05
NODES_PER_CLOCK_CHECK = 256
MAX_DEPTH = 64
MAX_TABLE_ENTRIES = 500000
KILLERS_PER_PLY = 2  # quiet moves that caused a cutoff at the same ply, tried early
LEAF_STALEMATE_PIECES = 3  # in quiet positions, look for stalemate only with this few pieces

# Piece-square tables from White's side, listed rank 8 first as on a printed board.
PAWN_TABLE = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
ROOK_TABLE = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
]
QUEEN_TABLE = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
KING_MIDDLEGAME_TABLE = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
KING_ENDGAME_TABLE = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]
PIECE_TABLES = {
    chess.PAWN: PAWN_TABLE, chess.KNIGHT: KNIGHT_TABLE, chess.BISHOP: BISHOP_TABLE,
    chess.ROOK: ROOK_TABLE, chess.QUEEN: QUEEN_TABLE,
}


def table_value(table, square, color):
    """Look up a printed table for a square, mirroring it for Black."""
    return table[square ^ 56] if color == chess.WHITE else table[square]


# Material plus piece-square value for every (colour, piece, square), computed once at import.
PIECE_SQUARE_SCORE = {
    color: {
        piece_type: [PIECE_VALUES[piece_type] + table_value(table, square, color) for square in chess.SQUARES]
        for piece_type, table in PIECE_TABLES.items()
    }
    for color in chess.COLORS
}
KING_SCORE = {
    color: [(table_value(KING_MIDDLEGAME_TABLE, square, color), table_value(KING_ENDGAME_TABLE, square, color))
            for square in chess.SQUARES]
    for color in chess.COLORS
}


def passed_pawn_mask(square, color):
    """Squares in front of a pawn on its own and adjacent files; no enemy pawn there means passed."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    ranks_ahead = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
    mask = 0
    for ahead in ranks_ahead:
        for side_file in (file - 1, file, file + 1):
            if 0 <= side_file <= 7:
                mask |= chess.BB_SQUARES[chess.square(side_file, ahead)]
    return mask


PASSED_PAWN_MASK = {color: [passed_pawn_mask(square, color) for square in chess.SQUARES] for color in chess.COLORS}
ADJACENT_FILES_MASK = [
    (chess.BB_FILES[file - 1] if file > 0 else 0) | (chess.BB_FILES[file + 1] if file < 7 else 0) for file in range(8)
]

# Search state for the current game (module variables persist between moves within one game).
transposition_table = {}
game_board = chess.Board()
game_position_counts = {}
synced_moves = []
search_clock = {"deadline": 0.0, "nodes": 0}


class SearchTimeout(Exception):
    """Raised inside the search when the move's time budget is spent."""


# Decision
def act(observation):
    """Choose a legal move within the clock, falling back to a safe move on any error."""
    try:
        move = decide(observation)
        if move in observation["legal_moves"]:
            return {"move": move}
    except Exception:
        pass
    return {"move": fallback_move(observation)}


def decide(observation):
    """Rebuild the game, set a time budget and run the iterative-deepening search."""
    started = time.monotonic()
    legal_moves = observation["legal_moves"]
    if len(legal_moves) == 1:
        return legal_moves[0]

    board = sync_game_board(observation)
    time_left = float(observation["time_remaining_s"])
    if time_left < EMERGENCY_TIME_S:
        return order_moves(board, list(board.legal_moves), None)[0].uci()
    if time_left < PANIC_TIME_S:
        return iterative_deepening(board, started + PANIC_BUDGET_S, max_depth=1).uci()

    budget = move_budget(time_left, int(observation["ply"]))
    return iterative_deepening(board, started + budget, MAX_DEPTH, soft_limit=started + budget * SOFT_LIMIT_SHARE,
                               extended_deadline=started + budget * TIME_EXTENSION_FACTOR).uci()


def fallback_move(observation):
    """The first legal move: always a valid answer."""
    return observation["legal_moves"][0]


# Strategy helpers
def move_budget(time_left, ply):
    """Share of the remaining clock for this move, keeping a fixed reserve."""
    expected_moves_left = max(TIME_MIN_MOVES, TIME_BASE_MOVES - ply / 2)
    return max(0.0, time_left - TIME_RESERVE_S) / expected_moves_left


def sync_game_board(observation):
    """Replay the new moves of the history so repetitions can be detected; restart from the FEN if it does not fit."""
    global game_board, game_position_counts, synced_moves
    history = observation["history"]
    try:
        if history[:len(synced_moves)] != synced_moves:
            raise ValueError("history does not continue the known game")
        if not game_position_counts:
            game_position_counts[chess.polyglot.zobrist_hash(game_board)] = 1
        for uci in history[len(synced_moves):]:
            game_board.push_uci(uci)
            synced_moves.append(uci)
            key = chess.polyglot.zobrist_hash(game_board)
            game_position_counts[key] = game_position_counts.get(key, 0) + 1
        if game_board.fen().split()[:4] != observation["fen"].split()[:4]:
            raise ValueError("replayed position differs from the observation")
    except ValueError:
        game_board = chess.Board(observation["fen"])
        game_position_counts = {chess.polyglot.zobrist_hash(game_board): 1}
        synced_moves = list(history)
    return game_board.copy(stack=False)


def iterative_deepening(board, deadline, max_depth, soft_limit=None, extended_deadline=None):
    """Search depth 1, 2, 3, ... and keep the best move of the last completed depth.

    If time runs out inside a depth, a root move that already proved better at that depth is used.
    If the best move's score drops sharply at a new depth, the search may run until extended_deadline.
    """
    search_clock["deadline"] = deadline
    search_clock["nodes"] = 0
    if len(transposition_table) > MAX_TABLE_ENTRIES:
        transposition_table.clear()

    root_eval = evaluate_board(board) * (1 if board.turn == chess.WHITE else -1)
    if root_eval > CONTEMPT_MARGIN:
        draw_score_for_us = -CONTEMPT
    elif root_eval < -CONTEMPT_MARGIN:
        draw_score_for_us = CONTEMPT
    else:
        draw_score_for_us = 0
    context = {"us": board.turn, "draw_score": draw_score_for_us, "path": [], "killers": {},
               "root_order": None, "previous_score": None, "extended_deadline": extended_deadline}

    best_move = order_moves(board, list(board.legal_moves), None)[0]
    for depth in range(1, max_depth + 1):
        context["partial_best"] = None
        try:
            score, move = search_root(board, depth, context)
        except SearchTimeout:
            if context["partial_best"] is not None:
                best_move = context["partial_best"]
            break
        best_move = move
        context["previous_score"] = score
        if abs(score) >= MATE_THRESHOLD:
            break
        if soft_limit is not None and time.monotonic() > soft_limit:
            break
    return best_move


def search_root(board, depth, context):
    """Alpha-beta over the root moves at one depth, ordered by the previous depth's scores.

    Returns (score, best move).
    """
    key = chess.polyglot.zobrist_hash(board)
    moves = context["root_order"] or order_moves(board, list(board.legal_moves), None)
    alpha, beta = -INFINITY, INFINITY
    best_move = moves[0]
    scores = {}
    context["path"].append(key)
    try:
        for move in moves:
            board.push(move)
            score = -negamax(board, depth - 1, -beta, -alpha, 1, context)
            board.pop()
            scores[move] = score
            if move is moves[0]:
                extend_if_score_drops(score, context)
            if score > alpha:
                alpha, best_move = score, move
                context["partial_best"] = move
    finally:
        context["path"].pop()
    context["root_order"] = sorted(moves, key=lambda move: scores[move], reverse=True)
    transposition_table[key] = (depth, alpha, "exact", best_move)
    return alpha, best_move


def extend_if_score_drops(score, context):
    """A critical move: if the previous best move now scores much worse, allow more time to find another."""
    previous = context["previous_score"]
    if previous is not None and context["extended_deadline"] is not None and score < previous - SCORE_DROP_MARGIN:
        search_clock["deadline"] = max(search_clock["deadline"], context["extended_deadline"])


def negamax(board, depth, alpha, beta, ply, context):
    """Alpha-beta in negamax form: the score is from the side to move's point of view."""
    count_node()
    key = chess.polyglot.zobrist_hash(board)
    draw_score = context["draw_score"] if board.turn == context["us"] else -context["draw_score"]
    if is_search_draw(board, key, context["path"]):
        return draw_score
    if depth <= 0:
        return quiescence(board, alpha, beta, ply, draw_score)

    original_alpha = alpha
    entry = transposition_table.get(key)
    table_move = None
    if entry is not None:
        entry_depth, entry_score, entry_flag, table_move = entry
        if entry_depth >= depth and abs(entry_score) < MATE_THRESHOLD:
            if entry_flag == "exact":
                return entry_score
            if entry_flag == "lower" and entry_score >= beta:
                return entry_score
            if entry_flag == "upper" and entry_score <= alpha:
                return entry_score

    moves = list(board.legal_moves)
    if not moves:
        return -MATE_SCORE + ply if board.is_check() else draw_score

    best_score, best_move = -INFINITY, None
    context["path"].append(key)
    try:
        killers = context["killers"].setdefault(ply, [])
        for move in order_moves(board, moves, table_move, killers):
            board.push(move)
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, context)
            board.pop()
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                if not board.is_capture(move) and move not in killers:
                    killers.insert(0, move)
                    del killers[KILLERS_PER_PLY:]
                break
    finally:
        context["path"].pop()

    if best_score <= original_alpha:
        flag = "upper"
    elif best_score >= beta:
        flag = "lower"
    else:
        flag = "exact"
    transposition_table[key] = (depth, best_score, flag, best_move)
    return best_score


def quiescence(board, alpha, beta, ply, draw_score):
    """Keep searching captures (or check evasions) until the position is quiet, then evaluate."""
    count_node()
    if board.is_insufficient_material():
        return draw_score
    in_check = board.is_check()
    if in_check:
        moves = list(board.legal_moves)
        if not moves:
            return -MATE_SCORE + ply
        best_score = -INFINITY
    else:
        if chess.popcount(board.occupied_co[board.turn]) <= LEAF_STALEMATE_PIECES and not any(board.generate_legal_moves()):
            return draw_score
        # Stand pat: the side to move may decline every capture and keep the static score.
        best_score = evaluate_board(board) * (1 if board.turn == chess.WHITE else -1)
        if best_score >= beta:
            return best_score
        alpha = max(alpha, best_score)
        moves = list(board.generate_legal_captures())

    for move in order_moves(board, moves, None):
        board.push(move)
        score = -quiescence(board, -beta, -alpha, ply + 1, -draw_score)
        board.pop()
        if score > best_score:
            best_score = score
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return best_score


def count_node():
    """Count a visited position and stop the search once the deadline has passed."""
    search_clock["nodes"] += 1
    if search_clock["nodes"] % NODES_PER_CLOCK_CHECK == 0 and time.monotonic() > search_clock["deadline"]:
        raise SearchTimeout


def is_search_draw(board, key, path):
    """Draws inside the search: fifty moves, too little material, or any repeated position."""
    if board.halfmove_clock >= 100 or board.is_insufficient_material():
        return True
    return key in game_position_counts or key in path


def order_moves(board, moves, table_move, killers=()):
    """Table move first, then captures by MVV-LVA and promotions, then killer moves, then quiet moves."""
    def priority(move):
        if move == table_move:
            return 100000
        if move in killers:
            return 1000
        score = 0
        if board.is_capture(move):
            victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
            attacker = board.piece_type_at(move.from_square)
            score += 10 * PIECE_VALUES[victim] - PIECE_VALUES[attacker] + 10000
        if move.promotion:
            score += PIECE_VALUES[move.promotion] + 5000
        return score

    return sorted(moves, key=priority, reverse=True)


def evaluate_board(board):
    """Weighted sum of features from White's point of view, without game-over checks."""
    score = 0
    phase_material = 0
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        tables = PIECE_SQUARE_SCORE[color]
        for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            mask = board.pieces_mask(piece_type, color)
            for square in chess.scan_forward(mask):
                score += sign * tables[piece_type][square]
            if piece_type != chess.PAWN:
                phase_material += chess.popcount(mask) * PIECE_VALUES[piece_type]
        if chess.popcount(board.pieces_mask(chess.BISHOP, color)) >= 2:
            score += sign * BISHOP_PAIR_BONUS
        score += sign * pawn_structure(board, color)

    phase = min(phase_material, FULL_PHASE_MATERIAL)
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        king_square = board.king(color)
        if king_square is not None:
            middlegame, endgame = KING_SCORE[color][king_square]
            score += sign * (middlegame * phase + endgame * (FULL_PHASE_MATERIAL - phase)) // FULL_PHASE_MATERIAL
    return score


def pawn_structure(board, color):
    """Bonus for passed pawns, penalties for doubled and isolated pawns."""
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    score = 0
    for square in chess.scan_forward(own_pawns):
        file = chess.square_file(square)
        if not own_pawns & ADJACENT_FILES_MASK[file]:
            score -= ISOLATED_PAWN_PENALTY
        if not enemy_pawns & PASSED_PAWN_MASK[color][square]:
            rank = chess.square_rank(square)
            score += PASSED_PAWN_BONUS[rank if color == chess.WHITE else 7 - rank]
    for file_mask in chess.BB_FILES:
        pawns_on_file = chess.popcount(own_pawns & file_mask)
        if pawns_on_file > 1:
            score -= DOUBLED_PAWN_PENALTY * (pawns_on_file - 1)
    return score


def terminal_score(board):
    """Score of a finished game from White's point of view, or None if the game goes on."""
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
    if board.is_game_over() or board.halfmove_clock >= 100:
        return 0
    return None


# Textbook functions
def evaluate(fen):
    """Heuristic score of a position from White's point of view (mate is large, draws are 0)."""
    board = chess.Board(fen)
    final = terminal_score(board)
    return float(final if final is not None else evaluate_board(board))


def minimax(fen, depth):
    """Plain minimax to a fixed depth. Returns the value and the number of positions visited."""
    board = chess.Board(fen)
    counter = {"nodes": 0}

    def search(remaining):
        counter["nodes"] += 1
        final = terminal_score(board)
        if final is not None:
            return final
        if remaining == 0:
            return evaluate_board(board)
        values = []
        for move in list(board.legal_moves):
            board.push(move)
            values.append(search(remaining - 1))
            board.pop()
        return max(values) if board.turn == chess.WHITE else min(values)

    value = search(depth)
    return {"value": float(value), "nodes": counter["nodes"]}


def alphabeta(fen, depth):
    """Minimax with alpha-beta pruning: same value, fewer positions visited."""
    board = chess.Board(fen)
    counter = {"nodes": 0}

    def search(remaining, alpha, beta):
        counter["nodes"] += 1
        final = terminal_score(board)
        if final is not None:
            return final
        if remaining == 0:
            return evaluate_board(board)
        if board.turn == chess.WHITE:
            value = -INFINITY
            for move in list(board.legal_moves):
                board.push(move)
                value = max(value, search(remaining - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = INFINITY
            for move in list(board.legal_moves):
                board.push(move)
                value = min(value, search(remaining - 1, alpha, beta))
                board.pop()
                beta = min(beta, value)
                if alpha >= beta:
                    break
        return value

    value = search(depth, -INFINITY, INFINITY)
    return {"value": float(value), "nodes": counter["nodes"]}
