"""Chess agent, variant A.

Decision procedure (see README, "Chess"):
  * Depth-limited minimax with alpha-beta pruning (White = MAX, Black = MIN).
  * Iterative deepening: depth 1, 2, 3, ... until the time budget for the move is spent.
  * Heuristic evaluation: a weighted linear sum of features (material + piece-square
    placement, tapered between middlegame and endgame, plus a few structural terms).
  * Cutoff test: at depth 0 the search continues through captures only (quiescence),
    so that positions are only evaluated when they are quiet (horizon effect).
  * Move ordering (best move from the table, captures by MVV-LVA, killer moves) and a
    transposition table, both standard alpha-beta improvements.

python-chess is used only for the board, move generation and the rules.
"""
import gc
import time

import chess

# The search creates no reference cycles, so the cyclic garbage collector is not needed.
# Its pauses (tens of ms with a large transposition table) could otherwise cost clock time.
gc.disable()

# ---------------------------------------------------------------------------------
# Evaluation weights (centipawns). Piece values and piece-square tables are the
# published PeSTO values (Chess Programming Wiki); tables are written from White's
# side with a8 first, exactly as printed there.
# ---------------------------------------------------------------------------------

MG_VALUE = {chess.PAWN: 82, chess.KNIGHT: 337, chess.BISHOP: 365, chess.ROOK: 477, chess.QUEEN: 1025, chess.KING: 0}
EG_VALUE = {chess.PAWN: 94, chess.KNIGHT: 281, chess.BISHOP: 297, chess.ROOK: 512, chess.QUEEN: 936, chess.KING: 0}
PHASE_INC = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0}
MAX_PHASE = 24

MG_PST = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        98, 134, 61, 95, 68, 126, 34, -11,
        -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23,
        -27, -2, -5, 12, 17, 6, 10, -25,
        -26, -4, -4, -10, 3, 3, 33, -12,
        -35, -1, -20, -23, -15, 24, 38, -22,
        0, 0, 0, 0, 0, 0, 0, 0],
    chess.KNIGHT: [
        -167, -89, -34, -49, 61, -97, -15, -107,
        -73, -41, 72, 36, 23, 62, 7, -17,
        -47, 60, 37, 65, 84, 129, 73, 44,
        -9, 17, 19, 53, 37, 69, 18, 22,
        -13, 4, 16, 13, 28, 19, 21, -8,
        -23, -9, 12, 10, 19, 17, 25, -16,
        -29, -53, -12, -3, -1, 18, -14, -19,
        -105, -21, -58, -33, -17, -28, -19, -23],
    chess.BISHOP: [
        -29, 4, -82, -37, -25, -42, 7, -8,
        -26, 16, -18, -13, 30, 59, 18, -47,
        -16, 37, 43, 40, 35, 50, 37, -2,
        -4, 5, 19, 50, 37, 37, 7, -2,
        -6, 13, 13, 26, 34, 12, 10, 4,
        0, 15, 15, 15, 14, 27, 18, 10,
        4, 15, 16, 0, 7, 21, 33, 1,
        -33, -3, -14, -21, -13, -12, -39, -21],
    chess.ROOK: [
        32, 42, 32, 51, 63, 9, 31, 43,
        27, 32, 58, 62, 80, 67, 26, 44,
        -5, 19, 26, 36, 17, 45, 61, 16,
        -24, -11, 7, 26, 24, 35, -8, -20,
        -36, -26, -12, -1, 9, -7, 6, -23,
        -45, -25, -16, -17, 3, 0, -5, -33,
        -44, -16, -20, -9, -1, 11, -6, -71,
        -19, -13, 1, 17, 16, 7, -37, -26],
    chess.QUEEN: [
        -28, 0, 29, 12, 59, 44, 43, 45,
        -24, -39, -5, 1, -16, 57, 28, 54,
        -13, -17, 7, 8, 29, 56, 47, 57,
        -27, -27, -16, -16, -1, 17, -2, 1,
        -9, -26, -9, -10, -2, -4, 3, -3,
        -14, 2, -11, -2, -5, 2, 14, 5,
        -35, -8, 11, 2, 8, 15, -3, 1,
        -1, -18, -9, 10, -15, -25, -31, -50],
    chess.KING: [
        -65, 23, 16, -15, -56, -34, 2, 13,
        29, -1, -20, -7, -8, -4, -38, -29,
        -9, 24, 2, -16, -20, 6, 22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49, -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
        1, 7, -8, -64, -43, -16, 9, 8,
        -15, 36, 12, -54, 8, -28, 24, 14],
}

EG_PST = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        178, 173, 158, 134, 147, 132, 165, 187,
        94, 100, 85, 67, 56, 53, 82, 84,
        32, 24, 13, 5, -2, 4, 17, 17,
        13, 9, -3, -7, -7, -8, 3, -1,
        4, 7, -6, 1, 0, -5, -1, -8,
        13, 8, 8, 10, 13, 0, 2, -7,
        0, 0, 0, 0, 0, 0, 0, 0],
    chess.KNIGHT: [
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25, -8, -25, -2, -9, -25, -24, -52,
        -24, -20, 10, 9, -1, -9, -19, -41,
        -17, 3, 22, 22, 22, 11, 8, -18,
        -18, -6, 16, 25, 16, 17, 4, -18,
        -23, -3, -1, 15, 10, -3, -20, -22,
        -42, -20, -10, -5, -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64],
    chess.BISHOP: [
        -14, -21, -11, -8, -7, -9, -17, -24,
        -8, -4, 7, -12, -3, -13, -4, -14,
        2, -8, 0, -1, -2, 6, 0, 4,
        -3, 9, 12, 9, 14, 10, 3, 2,
        -6, 3, 13, 19, 7, 10, -3, -9,
        -12, -3, 8, 10, 13, 3, -7, -15,
        -14, -18, -7, -1, 4, -9, -15, -27,
        -23, -9, -23, -5, -9, -16, -5, -17],
    chess.ROOK: [
        13, 10, 18, 15, 12, 12, 8, 5,
        11, 13, 13, 11, -3, 3, 8, 3,
        7, 7, 7, 5, 4, -3, -5, -3,
        4, 3, 13, 1, 2, 1, -1, 2,
        3, 5, 8, 4, -5, -6, -8, -11,
        -4, 0, -5, -1, -7, -12, -8, -16,
        -6, -6, 0, 2, -9, -9, -11, -3,
        -9, 2, 3, -1, -5, -13, 4, -20],
    chess.QUEEN: [
        -9, 22, 22, 27, 27, 19, 10, 20,
        -17, 20, 32, 41, 58, 25, 30, 0,
        -20, 6, 9, 49, 47, 35, 19, 9,
        3, 22, 24, 45, 57, 40, 57, 36,
        -18, 28, 19, 47, 31, 34, 39, 23,
        -16, -27, 15, 6, 9, 17, 10, 5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43, -5, -32, -20, -41],
    chess.KING: [
        -74, -35, -18, -18, -11, 15, 4, -17,
        -12, 17, 14, 17, 17, 38, 23, 11,
        10, 17, 23, 15, 20, 45, 44, 13,
        -8, 22, 24, 27, 26, 33, 26, 3,
        -18, -4, 21, 24, 27, 23, 9, -11,
        -19, -3, 11, 21, 23, 16, 7, -9,
        -27, -11, 4, 13, 14, 4, -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43],
}


def _signed_tables(values, pst):
    """TABLE[color][piece_type][square]: value + placement, signed from White's view."""
    table = {chess.WHITE: {}, chess.BLACK: {}}
    for piece_type in chess.PIECE_TYPES:
        # python-chess numbers a1 = 0; the printed tables start at a8, hence the flip.
        table[chess.WHITE][piece_type] = [values[piece_type] + pst[piece_type][sq ^ 56] for sq in chess.SQUARES]
        table[chess.BLACK][piece_type] = [-(values[piece_type] + pst[piece_type][sq]) for sq in chess.SQUARES]
    return table


MG_TABLE = _signed_tables(MG_VALUE, MG_PST)
EG_TABLE = _signed_tables(EG_VALUE, EG_PST)

TEMPO = 10            # small bonus for the side to move
BISHOP_PAIR = 30      # two bishops cooperate well
MATE = 100000         # score of a checkmate (minus the distance to it in the search)
MATE_BOUND = MATE - 1000
INF = 10 ** 9


# ---------------------------------------------------------------------------------
# Heuristic evaluation function: E(s) = sum_i w_i * f_i(s), from White's point of view
# ---------------------------------------------------------------------------------


def material_and_placement(board):
    """Middlegame sum, endgame sum and game phase, computed from scratch."""
    mg = eg = phase = 0
    for color in chess.COLORS:
        mg_t, eg_t = MG_TABLE[color], EG_TABLE[color]
        for piece_type in chess.PIECE_TYPES:
            for sq in chess.scan_forward(board.pieces_mask(piece_type, color)):
                mg += mg_t[piece_type][sq]
                eg += eg_t[piece_type][sq]
                phase += PHASE_INC[piece_type]
    return mg, eg, phase


def move_delta(board, move):
    """Change of (mg, eg, phase) caused by `move`, computed before it is pushed.

    This lets the search update the linear sum in O(1) per move instead of
    re-adding all pieces at every leaf. It gives exactly the same numbers as
    material_and_placement() on the resulting position.
    """
    frm, to = move.from_square, move.to_square
    color = board.turn
    piece = board.piece_type_at(frm)
    mg_t, eg_t = MG_TABLE[color], EG_TABLE[color]
    d_mg = -mg_t[piece][frm]
    d_eg = -eg_t[piece][frm]
    d_phase = 0
    promotion = move.promotion
    if promotion:
        d_mg += mg_t[promotion][to]
        d_eg += eg_t[promotion][to]
        d_phase += PHASE_INC[promotion]
    else:
        d_mg += mg_t[piece][to]
        d_eg += eg_t[piece][to]
    captured = board.piece_type_at(to)
    if captured:
        d_mg -= MG_TABLE[not color][captured][to]
        d_eg -= EG_TABLE[not color][captured][to]
        d_phase -= PHASE_INC[captured]
    elif piece == chess.PAWN and to == board.ep_square:
        victim_sq = to - 8 if color == chess.WHITE else to + 8
        d_mg -= MG_TABLE[not color][chess.PAWN][victim_sq]
        d_eg -= EG_TABLE[not color][chess.PAWN][victim_sq]
    elif piece == chess.KING and abs(to - frm) == 2:  # castling also moves a rook
        rook_from, rook_to = (frm + 3, frm + 1) if to > frm else (frm - 4, frm - 1)
        d_mg += mg_t[chess.ROOK][rook_to] - mg_t[chess.ROOK][rook_from]
        d_eg += eg_t[chess.ROOK][rook_to] - eg_t[chess.ROOK][rook_from]
    return d_mg, d_eg, d_phase


def static_eval(board, mg, eg, phase):
    """Score of a non-terminal position from White's view, given its (mg, eg, phase)."""
    p = phase if phase < MAX_PHASE else MAX_PHASE
    score = (mg * p + eg * (MAX_PHASE - p)) // MAX_PHASE
    white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    bishops = board.bishops
    if chess.popcount(bishops & white) >= 2:
        score += BISHOP_PAIR
    if chess.popcount(bishops & black) >= 2:
        score -= BISHOP_PAIR
    score += TEMPO if board.turn == chess.WHITE else -TEMPO
    return score


def evaluate_board(board):
    """Full evaluation of a board: terminal utility if the game is over, else E(s)."""
    if board.is_checkmate():
        return -MATE if board.turn == chess.WHITE else MATE
    if (board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100
            or board.is_repetition(3)):
        return 0
    mg, eg, phase = material_and_placement(board)
    return static_eval(board, mg, eg, phase)


# ---------------------------------------------------------------------------------
# Game search: iterative deepening alpha-beta with quiescence and a transposition table
# ---------------------------------------------------------------------------------

EXACT, LOWER, UPPER = 0, 1, 2
MAX_PLY = 64
TT_MAX_ENTRIES = 400_000
_TT = {}  # position key -> (depth, flag, value, best_move); kept between moves of a game


class TimeUp(Exception):
    """Raised inside the search when the hard deadline for this move has passed."""


def _to_tt(value, ply):
    """Mate scores are stored relative to the node, not to the root."""
    if value > MATE_BOUND:
        return value + ply
    if value < -MATE_BOUND:
        return value - ply
    return value


def _from_tt(value, ply):
    if value > MATE_BOUND:
        return value - ply
    if value < -MATE_BOUND:
        return value + ply
    return value


class Searcher:
    """Holds the state of one decision: board, deadline, counters and heuristics."""

    def __init__(self, board, deadline, history_counts):
        self.board = board
        self.deadline = deadline
        self.nodes = 0
        self.seen = history_counts        # positions on the game history + current path
        self.killers = [[None, None] for _ in range(MAX_PLY + 1)]
        self.root_best = None             # best root move found in the current iteration
        self.root_value = 0

    # -- move ordering ---------------------------------------------------------

    def _order(self, moves, tt_move, ply):
        """Sort moves: table move, captures (most valuable victim first), promotions,
        killer moves, then quiet moves that improve piece placement the most."""
        board = self.board
        mg_t = MG_TABLE[board.turn]
        killers = self.killers[ply]
        ep = board.ep_square
        scored = []
        for move in moves:
            if move == tt_move:
                continue
            frm, to = move.from_square, move.to_square
            piece = board.piece_type_at(frm)
            victim = board.piece_type_at(to)
            if victim:
                score = 1_000_000 + 100 * victim - piece
            elif piece == chess.PAWN and to == ep:
                score = 1_000_000 + 100 - 1
            elif move.promotion:
                score = 900_000 + move.promotion
            elif move == killers[0]:
                score = 800_000
            elif move == killers[1]:
                score = 799_999
            else:
                score = mg_t[piece][to] - mg_t[piece][frm]
                if board.turn == chess.BLACK:
                    score = -score
            scored.append((score, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]

    def _store_killer(self, move, ply):
        killers = self.killers[ply]
        if killers[0] != move:
            killers[1] = killers[0]
            killers[0] = move

    # -- alpha-beta ------------------------------------------------------------

    def alphabeta(self, depth, alpha, beta, ply, mg, eg, phase):
        """Depth-limited minimax with alpha-beta pruning. Values are from White's view:
        White nodes maximise, Black nodes minimise."""
        self.nodes += 1
        if not self.nodes & 31 and time.perf_counter() > self.deadline:
            raise TimeUp
        board = self.board
        key = board._transposition_key()

        if ply:
            # Draws by rule: fifty moves, repetition, insufficient material.
            if board.halfmove_clock >= 100 or key in self.seen:
                return 0
            if phase <= 2 and board.is_insufficient_material():
                return 0

        in_check = board.is_check()
        if in_check and ply < MAX_PLY:
            depth += 1  # check extension: never stop the search in the middle of a check
        if depth <= 0 or ply >= MAX_PLY:
            return self.quiescence(alpha, beta, ply, mg, eg, phase)

        tt_move = None
        entry = _TT.get(key)
        if entry is not None:
            e_depth, e_flag, e_value, tt_move = entry
            if ply and e_depth >= depth:
                value = _from_tt(e_value, ply)
                if e_flag == EXACT:
                    return value
                if e_flag == LOWER and value >= beta:
                    return value
                if e_flag == UPPER and value <= alpha:
                    return value

        maximizing = board.turn == chess.WHITE
        alpha_orig, beta_orig = alpha, beta
        best_value = -INF if maximizing else INF
        best_move = None
        added = key not in self.seen  # only the root can already be in the game history
        if added:
            self.seen[key] = 1

        moves = list(board.generate_legal_moves())
        if not moves:
            if added:
                del self.seen[key]
            if in_check:  # checkmate: bad for the side to move, sooner is worse
                return -(MATE - ply) if maximizing else MATE - ply
            return 0      # stalemate
        ordered = self._order(moves, tt_move, ply)
        if tt_move is not None and tt_move in moves:
            ordered.insert(0, tt_move)

        for move in ordered:
            d_mg, d_eg, d_phase = move_delta(board, move)
            board.push(move)
            value = self.alphabeta(depth - 1, alpha, beta, ply + 1, mg + d_mg, eg + d_eg, phase + d_phase)
            board.pop()
            if maximizing:
                if value > best_value:
                    best_value, best_move = value, move
                    if value > alpha:
                        alpha = value
            else:
                if value < best_value:
                    best_value, best_move = value, move
                    if value < beta:
                        beta = value
            if ply == 0 and move is best_move:
                self.root_best, self.root_value = move, value
            if alpha >= beta:  # cutoff: the opponent will never allow this line
                if not board.is_capture(move) and not move.promotion:
                    self._store_killer(move, ply)
                break

        if added:
            del self.seen[key]
        if best_value <= alpha_orig:
            flag = UPPER
        elif best_value >= beta_orig:
            flag = LOWER
        else:
            flag = EXACT
        if len(_TT) >= TT_MAX_ENTRIES:
            _TT.clear()
        _TT[key] = (depth, flag, _to_tt(best_value, ply), best_move)
        return best_value

    def quiescence(self, alpha, beta, ply, mg, eg, phase):
        """Cutoff test: only evaluate quiet positions. Captures and promotions are
        searched further; the side to move may also 'stand pat' on the static score."""
        self.nodes += 1
        if not self.nodes & 31 and time.perf_counter() > self.deadline:
            raise TimeUp
        board = self.board
        maximizing = board.turn == chess.WHITE

        if board.is_check():
            moves = list(board.generate_legal_moves())
            if not moves:
                return -(MATE - ply) if maximizing else MATE - ply
            best_value = -INF if maximizing else INF
            if ply >= MAX_PLY:
                return static_eval(board, mg, eg, phase)
            moves = self._order(moves, None, ply)
        else:
            stand_pat = static_eval(board, mg, eg, phase)
            if ply >= MAX_PLY:
                return stand_pat
            if maximizing:
                if stand_pat >= beta:
                    return stand_pat
                if stand_pat > alpha:
                    alpha = stand_pat
            else:
                if stand_pat <= alpha:
                    return stand_pat
                if stand_pat < beta:
                    beta = stand_pat
            best_value = stand_pat
            moves = self._order(self._noisy_moves(), None, MAX_PLY)

        for move in moves:
            d_mg, d_eg, d_phase = move_delta(board, move)
            board.push(move)
            value = self.quiescence(alpha, beta, ply + 1, mg + d_mg, eg + d_eg, phase + d_phase)
            board.pop()
            if maximizing:
                if value > best_value:
                    best_value = value
                    if value > alpha:
                        alpha = value
            else:
                if value < best_value:
                    best_value = value
                    if value < beta:
                        beta = value
            if alpha >= beta:
                break
        return best_value

    def _noisy_moves(self):
        """Legal captures plus queen promotions."""
        board = self.board
        moves = list(board.generate_legal_captures())
        promo_rank = chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2
        pawns = board.pawns & board.occupied_co[board.turn] & promo_rank
        if pawns:
            for move in board.generate_legal_moves(from_mask=pawns):
                if move.promotion == chess.QUEEN and not board.is_capture(move):
                    moves.append(move)
        return moves


# ---------------------------------------------------------------------------------
# Game state kept between calls (module variables persist within one game)
# ---------------------------------------------------------------------------------

_GAME = {"board": None, "moves": [], "keys": []}


def _sync_board(observation):
    """Return the current board with its move history, so repetitions are known.

    Only the new moves are pushed onto the board kept from the previous call. If
    anything does not match the observed FEN, fall back to a board from the FEN.
    """
    history = observation.get("history") or []
    fen = observation["fen"]
    board, moves, keys = _GAME["board"], _GAME["moves"], _GAME["keys"]
    if board is None or len(moves) > len(history) or history[:len(moves)] != moves:
        board, moves, keys = chess.Board(), [], [chess.Board()._transposition_key()]
    try:
        for uci in history[len(moves):]:
            board.push(chess.Move.from_uci(uci))
            moves.append(uci)
            keys.append(board._transposition_key())
        if board.fen() != fen:
            raise ValueError("history does not lead to the observed position")
    except ValueError:
        board, moves, keys = chess.Board(fen), [], [chess.Board(fen)._transposition_key()]
    _GAME.update(board=board, moves=moves, keys=keys)
    return board, keys


# ---------------------------------------------------------------------------------
# Time management
# ---------------------------------------------------------------------------------

SAFETY_MARGIN_S = 0.5     # never planned to be spent
MOVE_OVERHEAD_S = 0.004   # communication per move
MOVES_TO_GO = 28          # the remaining time is split as if this many moves were left
HARD_FACTOR = 3.0         # an iteration in progress may run up to this many soft budgets
NEXT_ITERATION = 0.6      # start a new iteration only before this fraction of the soft budget


def _time_budget(observation):
    """(soft, hard) seconds for this move. The soft limit decides whether a new
    iteration starts; the hard limit aborts the search in progress."""
    remaining = float(observation.get("time_remaining_s") or 0.0)
    usable = remaining - SAFETY_MARGIN_S - MOVE_OVERHEAD_S
    if usable <= 0.0:
        # Inside the safety margin: answer almost instantly (a shallow search only).
        quick = min(0.002, max(0.0003, remaining / 200.0))
        return quick, quick
    soft = usable / MOVES_TO_GO
    hard = min(usable * 0.25, soft * HARD_FACTOR)
    return soft, hard


def choose_move(board, history_keys, soft, hard, start):
    """Iterative deepening: search depth 1, 2, ... and keep the last finished answer."""
    legal = list(board.legal_moves)
    if len(legal) == 1:
        return legal[0], 0, 0
    searcher = Searcher(board, start + hard, {})
    # Positions already seen in the game since the last irreversible move count as draws.
    for key in history_keys[-(board.halfmove_clock + 1):-1]:
        searcher.seen[key] = 1
    best_move = searcher._order(legal, None, 0)[0]  # fallback if not even depth 1 finishes
    mg, eg, phase = material_and_placement(board)
    root_ply_len = len(board.move_stack)
    depth = 0
    for depth in range(1, MAX_PLY):
        searcher.root_best = None
        try:
            value = searcher.alphabeta(depth, -INF, INF, 0, mg, eg, phase)
        except TimeUp:
            while len(board.move_stack) > root_ply_len:
                board.pop()
            if searcher.root_best is not None:  # part of this iteration finished
                best_move = searcher.root_best
            break
        if searcher.root_best is not None:
            best_move = searcher.root_best
        if abs(value) > MATE_BOUND:
            break  # a forced mate was found (or cannot be avoided)
        if time.perf_counter() - start > soft * NEXT_ITERATION:
            break  # the next iteration would most likely not finish in time
    return best_move, depth, searcher.nodes


def act(observation):
    """Called once per move. Returns {"move": uci} with a legal move."""
    start = time.perf_counter()
    legal = observation.get("legal_moves") or []
    try:
        board, keys = _sync_board(observation)
        soft, hard = _time_budget(observation)
        move, _, _ = choose_move(board, keys, soft, hard, start)
        uci = move.uci()
        if uci in legal:
            return {"move": uci}
    except Exception:
        pass
    # Safety net: never return an illegal move or crash.
    if legal:
        return {"move": legal[0]}
    return {"move": "resign"}


# ---------------------------------------------------------------------------------
# Textbook algorithms
# ---------------------------------------------------------------------------------


def evaluate(fen):
    """Heuristic score of a position, from White's point of view (higher favours White).

    Checkmate scores +/-MATE, any draw scores 0, otherwise the weighted feature sum.
    """
    return float(evaluate_board(chess.Board(fen)))


def _game_over(board):
    """A finished game: checkmate, stalemate or an automatic draw."""
    return board.is_game_over(claim_draw=True)


def minimax(fen, depth):
    """Plain minimax to a fixed depth, scoring leaf positions with evaluate().

    Returns {"value": score, "nodes": positions_visited} (the root counts as a node).
    """
    board = chess.Board(fen)
    nodes = 0

    def value_of(remaining):
        nonlocal nodes
        nodes += 1
        if remaining == 0 or _game_over(board):
            return float(evaluate_board(board))
        values = []
        for move in list(board.legal_moves):
            board.push(move)
            values.append(value_of(remaining - 1))
            board.pop()
        return max(values) if board.turn == chess.WHITE else min(values)

    value = value_of(depth)
    return {"value": value, "nodes": nodes}


def alphabeta(fen, depth):
    """The same search with alpha-beta pruning. Returns {"value", "nodes"}.

    Same move order and leaf scores as minimax(), so the value is identical; branches
    that cannot change the decision (alpha >= beta) are skipped.
    """
    board = chess.Board(fen)
    nodes = 0

    def value_of(remaining, alpha, beta):
        nonlocal nodes
        nodes += 1
        if remaining == 0 or _game_over(board):
            return float(evaluate_board(board))
        if board.turn == chess.WHITE:
            value = -float("inf")
            for move in list(board.legal_moves):
                board.push(move)
                value = max(value, value_of(remaining - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = float("inf")
        for move in list(board.legal_moves):
            board.push(move)
            value = min(value, value_of(remaining - 1, alpha, beta))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    value = value_of(depth, -float("inf"), float("inf"))
    return {"value": value, "nodes": nodes}
