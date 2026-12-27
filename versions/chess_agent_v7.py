"""Chess agent v7.

Alpha-beta search in negamax form with iterative deepening, a transposition table, quiescence search,
check extensions and move ordering (previous best moves, MVV-LVA captures, killer and history moves);
moves after the first are tested with a minimal window before a full search. Positions are scored by a
weighted linear evaluation (PeSTO material and piece-square values blended by game phase, bishop pair
and pawn structure) that is updated move by move. Each move gets a share of the remaining clock, with
more time for critical moves, and draws are scored with contempt.
"""
import time

import chess

# Constants and learned parameters
MATE_SCORE = 100000
MATE_THRESHOLD = MATE_SCORE - 1000
INFINITY = 10 ** 9

PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
BISHOP_PAIR_BONUS = 30
DOUBLED_PAWN_PENALTY = 15
ISOLATED_PAWN_PENALTY = 15
PASSED_PAWN_BONUS = [0, 5, 10, 20, 35, 60, 100, 0]  # indexed by ranks advanced from the pawn's own side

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
MAX_PAWN_CACHE_ENTRIES = 100000
KILLERS_PER_PLY = 2  # quiet moves that caused a cutoff at the same ply, tried early
MAX_HISTORY_PRIORITY = 900  # history scores stay below killer moves in the move order
LEAF_STALEMATE_PIECES = 3  # in quiet positions, look for stalemate only with this few pieces

# PeSTO evaluation values (Ronald Friederich, published on the Chess Programming Wiki): material and
# piece-square values for the middlegame and for the endgame, from White's side, rank 8 first.
MIDDLEGAME_VALUES = {chess.PAWN: 82, chess.KNIGHT: 337, chess.BISHOP: 365, chess.ROOK: 477, chess.QUEEN: 1025, chess.KING: 0}
ENDGAME_VALUES = {chess.PAWN: 94, chess.KNIGHT: 281, chess.BISHOP: 297, chess.ROOK: 512, chess.QUEEN: 936, chess.KING: 0}
PHASE_WEIGHTS = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0}
FULL_PHASE = 24  # all minor pieces, rooks and queens still on the board
MIDDLEGAME_TABLES = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        98, 134, 61, 95, 68, 126, 34, -11,
        -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23,
        -27, -2, -5, 12, 17, 6, 10, -25,
        -26, -4, -4, -10, 3, 3, 33, -12,
        -35, -1, -20, -23, -15, 24, 38, -22,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    chess.KNIGHT: [
        -167, -89, -34, -49, 61, -97, -15, -107,
        -73, -41, 72, 36, 23, 62, 7, -17,
        -47, 60, 37, 65, 84, 129, 73, 44,
        -9, 17, 19, 53, 37, 69, 18, 22,
        -13, 4, 16, 13, 28, 19, 21, -8,
        -23, -9, 12, 10, 19, 17, 25, -16,
        -29, -53, -12, -3, -1, 18, -14, -19,
        -105, -21, -58, -33, -17, -28, -19, -23,
    ],
    chess.BISHOP: [
        -29, 4, -82, -37, -25, -42, 7, -8,
        -26, 16, -18, -13, 30, 59, 18, -47,
        -16, 37, 43, 40, 35, 50, 37, -2,
        -4, 5, 19, 50, 37, 37, 7, -2,
        -6, 13, 13, 26, 34, 12, 10, 4,
        0, 15, 15, 15, 14, 27, 18, 10,
        4, 15, 16, 0, 7, 21, 33, 1,
        -33, -3, -14, -21, -13, -12, -39, -21,
    ],
    chess.ROOK: [
        32, 42, 32, 51, 63, 9, 31, 43,
        27, 32, 58, 62, 80, 67, 26, 44,
        -5, 19, 26, 36, 17, 45, 61, 16,
        -24, -11, 7, 26, 24, 35, -8, -20,
        -36, -26, -12, -1, 9, -7, 6, -23,
        -45, -25, -16, -17, 3, 0, -5, -33,
        -44, -16, -20, -9, -1, 11, -6, -71,
        -19, -13, 1, 17, 16, 7, -37, -26,
    ],
    chess.QUEEN: [
        -28, 0, 29, 12, 59, 44, 43, 45,
        -24, -39, -5, 1, -16, 57, 28, 54,
        -13, -17, 7, 8, 29, 56, 47, 57,
        -27, -27, -16, -16, -1, 17, -2, 1,
        -9, -26, -9, -10, -2, -4, 3, -3,
        -14, 2, -11, -2, -5, 2, 14, 5,
        -35, -8, 11, 2, 8, 15, -3, 1,
        -1, -18, -9, 10, -15, -25, -31, -50,
    ],
    chess.KING: [
        -65, 23, 16, -15, -56, -34, 2, 13,
        29, -1, -20, -7, -8, -4, -38, -29,
        -9, 24, 2, -16, -20, 6, 22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49, -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
        1, 7, -8, -64, -43, -16, 9, 8,
        -15, 36, 12, -54, 8, -28, 24, 14,
    ],
}
ENDGAME_TABLES = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        178, 173, 158, 134, 147, 132, 165, 187,
        94, 100, 85, 67, 56, 53, 82, 84,
        32, 24, 13, 5, -2, 4, 17, 17,
        13, 9, -3, -7, -7, -8, 3, -1,
        4, 7, -6, 1, 0, -5, -1, -8,
        13, 8, 8, 10, 13, 0, 2, -7,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    chess.KNIGHT: [
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25, -8, -25, -2, -9, -25, -24, -52,
        -24, -20, 10, 9, -1, -9, -19, -41,
        -17, 3, 22, 22, 22, 11, 8, -18,
        -18, -6, 16, 25, 16, 17, 4, -18,
        -23, -3, -1, 15, 10, -3, -20, -22,
        -42, -20, -10, -5, -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64,
    ],
    chess.BISHOP: [
        -14, -21, -11, -8, -7, -9, -17, -24,
        -8, -4, 7, -12, -3, -13, -4, -14,
        2, -8, 0, -1, -2, 6, 0, 4,
        -3, 9, 12, 9, 14, 10, 3, 2,
        -6, 3, 13, 19, 7, 10, -3, -9,
        -12, -3, 8, 10, 13, 3, -7, -15,
        -14, -18, -7, -1, 4, -9, -15, -27,
        -23, -9, -23, -5, -9, -16, -5, -17,
    ],
    chess.ROOK: [
        13, 10, 18, 15, 12, 12, 8, 5,
        11, 13, 13, 11, -3, 3, 8, 3,
        7, 7, 7, 5, 4, -3, -5, -3,
        4, 3, 13, 1, 2, 1, -1, 2,
        3, 5, 8, 4, -5, -6, -8, -11,
        -4, 0, -5, -1, -7, -12, -8, -16,
        -6, -6, 0, 2, -9, -9, -11, -3,
        -9, 2, 3, -1, -5, -13, 4, -20,
    ],
    chess.QUEEN: [
        -9, 22, 22, 27, 27, 19, 10, 20,
        -17, 20, 32, 41, 58, 25, 30, 0,
        -20, 6, 9, 49, 47, 35, 19, 9,
        3, 22, 24, 45, 57, 40, 57, 36,
        -18, 28, 19, 47, 31, 34, 39, 23,
        -16, -27, 15, 6, 9, 17, 10, 5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43, -5, -32, -20, -41,
    ],
    chess.KING: [
        -74, -35, -18, -18, -11, 15, 4, -17,
        -12, 17, 14, 17, 17, 38, 23, 11,
        10, 17, 23, 15, 20, 45, 44, 13,
        -8, 22, 24, 27, 26, 33, 26, 3,
        -18, -4, 21, 24, 27, 23, 9, -11,
        -19, -3, 11, 21, 23, 16, 7, -9,
        -27, -11, 4, 13, 14, 4, -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43,
    ],
}


def table_value(table, square, color):
    """Look up a printed table for a square, mirroring it for Black."""
    return table[square ^ 56] if color == chess.WHITE else table[square]


# Material plus piece-square value for every (colour, piece, square), computed once at import.
MIDDLEGAME_SCORE = {
    color: {piece_type: [MIDDLEGAME_VALUES[piece_type] + table_value(MIDDLEGAME_TABLES[piece_type], square, color)
                         for square in chess.SQUARES] for piece_type in chess.PIECE_TYPES}
    for color in chess.COLORS
}
ENDGAME_SCORE = {
    color: {piece_type: [ENDGAME_VALUES[piece_type] + table_value(ENDGAME_TABLES[piece_type], square, color)
                         for square in chess.SQUARES] for piece_type in chess.PIECE_TYPES}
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
pawn_structure_cache = {}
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
            game_position_counts[position_key(game_board)] = 1
        for uci in history[len(synced_moves):]:
            game_board.push_uci(uci)
            synced_moves.append(uci)
            key = position_key(game_board)
            game_position_counts[key] = game_position_counts.get(key, 0) + 1
        if game_board.fen().split()[:4] != observation["fen"].split()[:4]:
            raise ValueError("replayed position differs from the observation")
    except ValueError:
        game_board = chess.Board(observation["fen"])
        game_position_counts = {position_key(game_board): 1}
        synced_moves = list(history)
    return game_board.copy(stack=False)


def position_key(board):
    """A cheap exact key of the position (piece placement, side to move, castling, en passant)."""
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
            board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK], board.turn, board.castling_rights,
            board.ep_square)


def iterative_deepening(board, deadline, max_depth, soft_limit=None, extended_deadline=None):
    """Search depth 1, 2, 3, ... and keep the best move of the last completed depth.

    If time runs out inside a depth, a root move that already proved better at that depth is used.
    If the best move's score drops sharply at a new depth, the search may run until extended_deadline.
    """
    search_clock["deadline"] = deadline
    search_clock["nodes"] = 0
    if len(transposition_table) > MAX_TABLE_ENTRIES:
        transposition_table.clear()

    material = material_of(board)
    root_eval = evaluate_position(board, material) * (1 if board.turn == chess.WHITE else -1)
    if root_eval > CONTEMPT_MARGIN:
        draw_score_for_us = -CONTEMPT
    elif root_eval < -CONTEMPT_MARGIN:
        draw_score_for_us = CONTEMPT
    else:
        draw_score_for_us = 0
    context = {"us": board.turn, "draw_score": draw_score_for_us, "path": [], "killers": {}, "history": {},
               "root_order": None, "previous_score": None, "extended_deadline": extended_deadline, "material": material}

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
    key = position_key(board)
    moves = context["root_order"] or order_moves(board, list(board.legal_moves), None)
    alpha, beta = -INFINITY, INFINITY
    best_move = moves[0]
    scores = {}
    context["path"].append(key)
    try:
        for move in moves:
            score = search_move(board, move, depth - 1, alpha, beta, 1, context, context["material"], move is moves[0])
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


def negamax(board, depth, alpha, beta, ply, context, material):
    """Alpha-beta in negamax form: the score is from the side to move's point of view."""
    count_node()
    key = position_key(board)
    draw_score = context["draw_score"] if board.turn == context["us"] else -context["draw_score"]
    if is_search_draw(board, key, context["path"]):
        return draw_score
    if board.is_check() and ply < MAX_DEPTH:
        depth += 1  # check extension: a king in check is never left at the search horizon
    if depth <= 0:
        return quiescence(board, alpha, beta, ply, draw_score, material)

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
        for index, move in enumerate(order_moves(board, moves, table_move, killers, context["history"])):
            score = search_move(board, move, depth - 1, alpha, beta, ply + 1, context, material, index == 0)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                if not board.is_capture(move):
                    remember_quiet_cutoff(move, depth, killers, context["history"], board.turn)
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


def search_move(board, move, depth, alpha, beta, ply, context, material, first):
    """Score one move for the side to move with alpha-beta.

    Thanks to move ordering the first move is usually the best, so every later move only has to be
    shown not to beat alpha. A minimal window (alpha, alpha + 1) proves that much more cheaply; only
    if the proof fails is the move searched again with the full window. The result stays exact.
    """
    child_material = material_after(board, move, material)
    board.push(move)
    try:
        if first:
            return -negamax(board, depth, -beta, -alpha, ply, context, child_material)
        score = -negamax(board, depth, -alpha - 1, -alpha, ply, context, child_material)
        if alpha < score < beta:
            score = -negamax(board, depth, -beta, -alpha, ply, context, child_material)
        return score
    finally:
        board.pop()


def quiescence(board, alpha, beta, ply, draw_score, material):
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
        best_score = evaluate_position(board, material) * (1 if board.turn == chess.WHITE else -1)
        if best_score >= beta:
            return best_score
        alpha = max(alpha, best_score)
        moves = list(board.generate_legal_captures())

    for move in order_moves(board, moves, None):
        child_material = material_after(board, move, material)
        board.push(move)
        score = -quiescence(board, -beta, -alpha, ply + 1, -draw_score, child_material)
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


def remember_quiet_cutoff(move, depth, killers, history, color):
    """A quiet move caused a cutoff: keep it as a killer for this ply and raise its history score."""
    if move not in killers:
        killers.insert(0, move)
        del killers[KILLERS_PER_PLY:]
    key = (color, move.from_square, move.to_square)
    history[key] = history.get(key, 0) + depth * depth


def order_moves(board, moves, table_move, killers=(), history=None):
    """Table move first, then captures by MVV-LVA and promotions, then killer moves, then quiet moves
    that caused many cutoffs earlier in this search (history)."""
    def priority(move):
        if move == table_move:
            return 100000
        if move in killers:
            return 1000
        if history and not move.promotion and not board.is_capture(move):
            return min(history.get((board.turn, move.from_square, move.to_square), 0), MAX_HISTORY_PRIORITY)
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
    return evaluate_position(board, material_of(board))


def material_of(board):
    """(middlegame score, endgame score, game phase) of material plus piece-square values, from scratch.

    The scores are from White's point of view; the phase counts minor pieces 1, rooks 2 and queens 4.
    """
    middlegame = endgame = phase = 0
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        middlegame_tables, endgame_tables = MIDDLEGAME_SCORE[color], ENDGAME_SCORE[color]
        for piece_type in chess.PIECE_TYPES:
            mask = board.pieces_mask(piece_type, color)
            for square in chess.scan_forward(mask):
                middlegame += sign * middlegame_tables[piece_type][square]
                endgame += sign * endgame_tables[piece_type][square]
            phase += chess.popcount(mask) * PHASE_WEIGHTS[piece_type]
    return middlegame, endgame, phase


def material_after(board, move, material):
    """material_of() after the move, updated from the current values before the move is played."""
    middlegame, endgame, phase = material
    color = board.turn
    sign = 1 if color == chess.WHITE else -1
    own_middlegame, own_endgame = MIDDLEGAME_SCORE[color], ENDGAME_SCORE[color]
    enemy_middlegame, enemy_endgame = MIDDLEGAME_SCORE[not color], ENDGAME_SCORE[not color]
    piece = board.piece_type_at(move.from_square)
    new_piece = move.promotion or piece
    middlegame += sign * (own_middlegame[new_piece][move.to_square] - own_middlegame[piece][move.from_square])
    endgame += sign * (own_endgame[new_piece][move.to_square] - own_endgame[piece][move.from_square])
    if move.promotion:
        phase += PHASE_WEIGHTS[move.promotion]
    if piece == chess.KING and board.is_castling(move):
        rank_start = move.to_square & 56
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook_from, rook_to = rank_start + 7, rank_start + 5
        else:
            rook_from, rook_to = rank_start, rank_start + 3
        middlegame += sign * (own_middlegame[chess.ROOK][rook_to] - own_middlegame[chess.ROOK][rook_from])
        endgame += sign * (own_endgame[chess.ROOK][rook_to] - own_endgame[chess.ROOK][rook_from])
    captured = board.piece_type_at(move.to_square)
    if captured:
        middlegame += sign * enemy_middlegame[captured][move.to_square]
        endgame += sign * enemy_endgame[captured][move.to_square]
        phase -= PHASE_WEIGHTS[captured]
    elif piece == chess.PAWN and move.to_square == board.ep_square:
        captured_square = move.to_square - 8 if color == chess.WHITE else move.to_square + 8
        middlegame += sign * enemy_middlegame[chess.PAWN][captured_square]
        endgame += sign * enemy_endgame[chess.PAWN][captured_square]
    return middlegame, endgame, phase


def evaluate_position(board, material):
    """Weighted sum of features from White's point of view, given the position's material_of() values.

    The middlegame and endgame scores are blended by the game phase, so the weights shift smoothly
    from middlegame to endgame values as pieces come off the board.
    """
    middlegame, endgame, phase = material
    phase = min(phase, FULL_PHASE)
    score = (middlegame * phase + endgame * (FULL_PHASE - phase)) // FULL_PHASE
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        if chess.popcount(board.pieces_mask(chess.BISHOP, color)) >= 2:
            score += sign * BISHOP_PAIR_BONUS
    return score + cached_pawn_structure(board)


def cached_pawn_structure(board):
    """Pawn structure from White's view, computed once per pawn placement."""
    key = (board.pawns & board.occupied_co[chess.WHITE], board.pawns & board.occupied_co[chess.BLACK])
    score = pawn_structure_cache.get(key)
    if score is None:
        if len(pawn_structure_cache) > MAX_PAWN_CACHE_ENTRIES:
            pawn_structure_cache.clear()
        score = pawn_structure(board, chess.WHITE) - pawn_structure(board, chess.BLACK)
        pawn_structure_cache[key] = score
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
