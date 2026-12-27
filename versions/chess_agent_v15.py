"""Chess agent v15.

Alpha-beta search in negamax form with iterative deepening, a transposition table, quiescence search,
check extensions and move ordering (previous best moves, MVV-LVA captures, killer and history moves,
piece-square gain); moves after the first are tested with a minimal window before a full search. The
search runs on our own compact board (a 120-character string seen from the side to move); python-chess
replays the game and checks every answer. Positions are scored by a weighted linear evaluation (PeSTO
material and piece-square values blended by game phase, bishop pair, pawn structure, king shelter and,
in won endgames, driving the losing king to the edge) whose material part is updated move by move.
Forward pruning gives more depth in the same time: null-move pruning, reverse futility pruning and
futility pruning of quiet moves near the leaves (never in check, on the principal variation or near mates);
as White also late move pruning and delta pruning of hopeless captures in the quiescence search.
As White, the first moves come from a small opening book: the main lines of opening theory used by the
variant C, always taking the most frequent move (measured: helps as White, not as Black).
Each move gets a share of the remaining clock that depends on how much material is left, with more time
for critical moves. The colour decides how a draw is valued: as White we play to win and a draw counts
slightly negative; as Black a draw counts slightly positive and exchanges are welcome. As White, late
quiet moves are first searched one ply less deeply and searched again at full depth only if they look
better (late move reductions); as Black every move is searched at full depth.
"""
import gc
import time

import chess

# Constants and learned parameters
MATE_SCORE = 100000
MATE_THRESHOLD = MATE_SCORE - 1000
BLACK_DRAW_VALUE = 25  # as Black a draw is welcome: it scores this much for us
WHITE_DRAW_PENALTY = 25  # as White we play to win: a draw costs this much
BLACK_SIMPLIFY_BONUS = 2  # as Black, per phase point of material that has left the board
INFINITY = 10 ** 9

PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
BISHOP_PAIR_BONUS = 30
KING_SHIELD_BONUS = (10, 5)  # own pawn one or two ranks in front of the king (middlegame)
MOPUP_MIN_ADVANTAGE = 300  # mop-up applies only when one side is clearly winning
MOPUP_MAX_PHASE = 6  # and only in the endgame
MOPUP_EDGE_BONUS = 10  # per step the losing king stands away from the centre
MOPUP_APPROACH_BONUS = 4  # per step the winning king comes closer
DOUBLED_PAWN_PENALTY = 15
ISOLATED_PAWN_PENALTY = 15
PASSED_PAWN_BONUS = [0, 5, 10, 20, 35, 60, 100, 0]  # indexed by ranks advanced from the pawn's own side

TIME_BASE_RESERVE_S = 0.15  # never planned: covers clock jitter
TIME_PER_MOVE_RESERVE_S = 0.0025  # communication overhead plus an instant answer, kept for every move we may still play
MAX_GAME_PLIES = 400  # games are stopped as a draw after this many plies
MIN_SEARCH_S = 0.002  # below this budget we answer instantly instead of searching
TIME_ENDGAME_MOVES = 15  # expected moves left once only kings and pawns remain
TIME_PHASE_MOVES = 30  # further expected moves when all pieces are still on the board
SOFT_LIMIT_SHARE = 0.5  # do not start a new depth after this share of the budget
TIME_EXTENSION_FACTOR = 3  # a critical move may use up to this many budgets
SCORE_DROP_MARGIN = 50  # the best move counts as critical when its score drops by more than this
NODES_PER_CLOCK_CHECK = 64
MAX_DEPTH = 64
MAX_TABLE_ENTRIES = 500000
MAX_PAWN_CACHE_ENTRIES = 100000
KILLERS_PER_PLY = 2  # quiet moves that caused a cutoff at the same ply, tried early
LMR_MIN_DEPTH = 3  # late move reductions only with at least this much depth left
NULL_MOVE_MIN_DEPTH = 3  # null-move pruning only with at least this much depth left (0 switches it off)
NULL_MOVE_REDUCTION = 2  # the null-move search is this many plies shallower (one more from depth 7)
REVERSE_FUTILITY_DEPTH = 3  # static score far above beta returns at once up to this depth (0: off)
REVERSE_FUTILITY_MARGIN = 120  # how far above beta, per ply of depth left
FUTILITY_DEPTH = 2  # quiet moves that cannot reach alpha are skipped up to this depth (0: off)
FUTILITY_MARGINS = (0, 150, 300)  # by depth left: the most a quiet move is assumed to gain
LATE_MOVE_PRUNING = True  # as White only (measured: +0.077 as White, +0.003 as Black)  # skip late quiet moves near the leaves (variant b)
LATE_MOVE_COUNTS = (0, 6, 10, 16)  # by depth left: quiet moves after this many legal moves are skipped
DELTA_MARGIN = 200  # as White only, like late move pruning  # quiescence: skip captures that cannot reach alpha even with this margin (0: off; variant b)
DELTA_MIN_PHASE = 6  # no delta pruning in the endgame
MEASURE_OVERHEAD = False  # plan the reserve with the measured communication overhead per move (variant d)
OVERHEAD_SAMPLES = 9  # the median of this many recent moves is used
OVERHEAD_FACTOR = 1.5  # safety factor on the measured overhead
INSTANT_MOVE_S = 0.001  # cost of our own instant answer
OVERHEAD_RESERVE_LIMITS = (0.0015, 0.010)  # per-move reserve stays within these bounds
LMR_FULL_DEPTH_MOVES = 3  # the first legal moves are always searched at full depth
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
    """Look up a printed table for a python-chess square, mirroring it for Black."""
    return table[square ^ 56] if color == chess.WHITE else table[square]


# Board representation: a 120-character string of 12 rows by 10 columns, so that every step off the
# board lands on a border character. The board is always seen from the side to move: upper case are
# our pieces, lower case the opponent's, "." an empty square and " " the border. Row 2 is the far rank
# and row 9 our own back rank, so our pawns always move north. After every move the string is turned
# around (reversed and case-swapped) for the opponent. A move is (from, to, promotion letter or "").
NORTH, SOUTH, EAST, WEST = -10, 10, 1, -1
KNIGHT_STEPS = (2 * NORTH + EAST, 2 * NORTH + WEST, 2 * SOUTH + EAST, 2 * SOUTH + WEST,
                2 * EAST + NORTH, 2 * EAST + SOUTH, 2 * WEST + NORTH, 2 * WEST + SOUTH)
STRAIGHT_STEPS = (NORTH, SOUTH, EAST, WEST)
DIAGONAL_STEPS = (NORTH + EAST, NORTH + WEST, SOUTH + EAST, SOUTH + WEST)
KING_STEPS = STRAIGHT_STEPS + DIAGONAL_STEPS
SLIDING_STEPS = {"B": DIAGONAL_STEPS, "R": STRAIGHT_STEPS, "Q": KING_STEPS}
PROMOTIONS = ("Q", "R", "B", "N")
LEFT_ROOK_SQUARE, RIGHT_ROOK_SQUARE = 91, 98
BOARD_INDICES = [10 * row + column for row in range(2, 10) for column in range(1, 9)]
PIECE_LETTERS = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B", chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K"}
LETTER_VALUES = {PIECE_LETTERS[piece_type]: value for piece_type, value in PIECE_VALUES.items()}
LETTER_PHASES = {PIECE_LETTERS[piece_type]: weight for piece_type, weight in PHASE_WEIGHTS.items()}
PAWN_KEY_TABLE = str.maketrans("NBRQKnbrqk", "..........")
# Pieces that can attack a square, by the opponent (lower case) or by the side to move (upper case):
# pawn, knight, king, straight sliders, diagonal sliders, and where an attacking pawn would stand.
ATTACKERS = {
    True: ("p", "n", "k", "rq", "bq", (NORTH + WEST, NORTH + EAST)),
    False: ("P", "N", "K", "RQ", "BQ", (SOUTH + WEST, SOUTH + EAST)),
}


def mover_square(square, color):
    """Index in the board string, as seen by `color`, of a python-chess square."""
    index = 10 * (9 - chess.square_rank(square)) + chess.square_file(square) + 1
    return index if color == chess.WHITE else 119 - index


SQUARE_OF_INDEX = {color: {mover_square(square, color): square for square in chess.SQUARES} for color in chess.COLORS}


def aligned_squares(king):
    """For a king square, which squares share a rank, file or diagonal with it."""
    aligned = [False] * 120
    if king in BOARD_INDICES:
        for step in KING_STEPS:
            square = king + step
            while square in BOARD_INDICES:
                aligned[square] = True
                square += step
    return aligned


ALIGNED_WITH = [aligned_squares(king) for king in range(120)]


def score_tables(values, tables):
    """Material plus piece-square value per (colour, piece letter, index as seen by that colour)."""
    scores = {}
    for color in chess.COLORS:
        scores[color] = {}
        for piece_type, letter in PIECE_LETTERS.items():
            row = [0] * 120
            for square in chess.SQUARES:
                row[mover_square(square, color)] = values[piece_type] + table_value(tables[piece_type], square, color)
            scores[color][letter] = row
    return scores


MIDDLEGAME_SCORE = score_tables(MIDDLEGAME_VALUES, MIDDLEGAME_TABLES)
ENDGAME_SCORE = score_tables(ENDGAME_VALUES, ENDGAME_TABLES)

# The search creates no reference cycles, so the cycle collector is switched off to avoid its pauses.
gc.disable()

# Colour strategy of the current move, set at the root: our colour decides how a draw is valued.
strategy = {"us": None, "draw_value": 0}

# Search state for the current game (module variables persist between moves within one game).
transposition_table = {}
pawn_structure_cache = {}
game_board = chess.Board()
game_position_keys = set()
synced_moves = []
search_clock = {"deadline": 0.0, "nodes": 0}
clock_memory = {}  # our last move: clock before it, ply, and the time we measured ourselves
overhead_samples = []  # communication overhead per move, measured during this game


class SearchTimeout(Exception):
    """Raised inside the search when the move's time budget is spent."""


# Decision
def act(observation):
    """Choose a legal move within the clock, falling back to a safe move on any error."""
    started = time.monotonic()
    move = fallback_move(observation)
    try:
        if MEASURE_OVERHEAD:
            note_overhead(observation)
        chosen = decide(observation)
        if chosen in observation["legal_moves"]:
            move = chosen
    except Exception:
        pass
    clock_memory.update(remaining=float(observation["time_remaining_s"]), ply=observation["ply"],
                        elapsed=time.monotonic() - started)
    return {"move": move}


def note_overhead(observation):
    """The match runner charges more than we measure ourselves (process wake-up, pipes): keep that difference."""
    if clock_memory and observation["ply"] == clock_memory["ply"] + 2:
        charged = clock_memory["remaining"] - float(observation["time_remaining_s"])
        overhead = charged - clock_memory["elapsed"]
        if 0 <= overhead < 0.5:
            overhead_samples.append(overhead)
            del overhead_samples[:-OVERHEAD_SAMPLES]


def per_move_reserve():
    """Reserve for each move the game can still last: fixed, or our instant answer plus the measured overhead."""
    if not MEASURE_OVERHEAD or not overhead_samples:
        return TIME_PER_MOVE_RESERVE_S
    median = sorted(overhead_samples)[len(overhead_samples) // 2]
    low, high = OVERHEAD_RESERVE_LIMITS
    return min(high, max(low, INSTANT_MOVE_S + OVERHEAD_FACTOR * median))


def decide(observation):
    """Rebuild the game, set a time budget and run the iterative-deepening search."""
    started = time.monotonic()
    legal_moves = observation["legal_moves"]
    try:
        book_move = BOOK.get(" ".join(observation["fen"].split()[:4]))
        if book_move in legal_moves:
            return book_move  # our own opening book (decision log 30): played at once
    except Exception:
        pass  # any problem with the book: search normally
    if len(legal_moves) == 1:
        return legal_moves[0]

    board = sync_game_board(observation)
    budget = move_budget(float(observation["time_remaining_s"]), int(observation["ply"]), game_phase(board))
    if budget < MIN_SEARCH_S:
        return instant_move(board)
    return iterative_deepening(board, started + budget, MAX_DEPTH, soft_limit=started + budget * SOFT_LIMIT_SHARE,
                               extended_deadline=started + budget * TIME_EXTENSION_FACTOR).uci()


def fallback_move(observation):
    """The first legal move: always a valid answer."""
    return observation["legal_moves"][0]


# Strategy helpers
def move_budget(time_left, ply, phase):
    """Share of the remaining clock for this move, above a reserve that still pays for an instant answer
    to every move the game can last. The more pieces are left, the more moves the game is expected to last."""
    expected_moves_left = TIME_ENDGAME_MOVES + TIME_PHASE_MOVES * min(phase, FULL_PHASE) / FULL_PHASE
    return max(0.0, time_left - time_reserve(ply)) / expected_moves_left


def game_phase(board):
    """Minor pieces count 1, rooks 2 and queens 4: 24 at the start, 0 with only kings and pawns."""
    return chess.popcount(board.knights | board.bishops) + 2 * chess.popcount(board.rooks) + 4 * chess.popcount(board.queens)


def time_reserve(ply):
    """Clock kept back: a small fixed margin plus the cost of an instant answer for each move still possible."""
    our_moves_left = max(0, MAX_GAME_PLIES - ply) // 2 + 1
    return TIME_BASE_RESERVE_S + per_move_reserve() * our_moves_left


def instant_move(board):
    """A move without search, for time trouble: the legal move with the best evaluation one move ahead."""
    position = position_from_board(board)
    best_move, best_score = None, -INFINITY
    for move in board.legal_moves:
        score = -evaluate_position(make_move(position, uci_to_move(move.uci(), board.turn)))
        if score > best_score:
            best_move, best_score = move, score
    return best_move.uci()


def sync_game_board(observation):
    """Replay the new moves of the history so repetitions can be detected; restart from the FEN if it does not fit."""
    global game_board, game_position_keys, synced_moves
    history = observation["history"]
    try:
        if history[:len(synced_moves)] != synced_moves:
            raise ValueError("history does not continue the known game")
        if not game_position_keys:
            game_position_keys.add(position_from_board(game_board))
        for uci in history[len(synced_moves):]:
            game_board.push_uci(uci)
            synced_moves.append(uci)
            game_position_keys.add(position_from_board(game_board))
        if game_board.fen().split()[:4] != observation["fen"].split()[:4]:
            raise ValueError("replayed position differs from the observation")
    except ValueError:
        game_board = chess.Board(observation["fen"])
        game_position_keys = {position_from_board(game_board)}
        synced_moves = list(history)
    return game_board.copy(stack=False)


def position_from_board(board):
    """Our position for a python-chess board: (board string, middlegame score, endgame score, phase,
    our castling rook squares, the opponent's castling rook squares, en-passant square, side to move).

    The scores are material plus piece-square values from the side to move's point of view; the phase
    counts minor pieces 1, rooks 2 and queens 4. The tuple also serves as the key of the position.
    """
    color = board.turn
    squares = [" "] * 120
    for index in BOARD_INDICES:
        squares[index] = "."
    middlegame = endgame = phase = 0
    for square, piece in board.piece_map().items():
        letter = PIECE_LETTERS[piece.piece_type]
        own = piece.color == color
        squares[mover_square(square, color)] = letter if own else letter.lower()
        sign = 1 if own else -1
        piece_index = mover_square(square, piece.color)
        middlegame += sign * MIDDLEGAME_SCORE[piece.color][letter][piece_index]
        endgame += sign * ENDGAME_SCORE[piece.color][letter][piece_index]
        phase += LETTER_PHASES[letter]
    en_passant = mover_square(board.ep_square, color) if board.ep_square is not None else 0
    return ("".join(squares), middlegame, endgame, phase, castling_squares(board, color, color),
            castling_squares(board, not color, color), en_passant, color)


def castling_squares(board, owner, viewer):
    """Sorted squares (as seen by `viewer`) of the rooks with which `owner` may still castle."""
    squares = []
    if board.has_queenside_castling_rights(owner):
        squares.append(mover_square(chess.A1 if owner == chess.WHITE else chess.A8, viewer))
    if board.has_kingside_castling_rights(owner):
        squares.append(mover_square(chess.H1 if owner == chess.WHITE else chess.H8, viewer))
    return tuple(sorted(squares))


def uci_to_move(uci, color):
    """Our move for a UCI string, played by `color`."""
    return (mover_square(chess.parse_square(uci[0:2]), color), mover_square(chess.parse_square(uci[2:4]), color),
            uci[4:].upper())


def move_to_uci(move, color):
    """The UCI string of our move, played by `color`."""
    start, end, promotion = move
    names = SQUARE_OF_INDEX[color]
    return chess.square_name(names[start]) + chess.square_name(names[end]) + promotion.lower()


def make_move(position, move):
    """Play a move and return the new position, turned around for the opponent.

    The scores are updated by the change the move causes instead of being recomputed.
    """
    board, middlegame, endgame, phase, own_castling, their_castling, en_passant, color = position
    start, end, promotion = move
    piece, captured = board[start], board[end]
    own_middlegame, own_endgame = MIDDLEGAME_SCORE[color], ENDGAME_SCORE[color]
    new_piece = promotion or piece
    middlegame += own_middlegame[new_piece][end] - own_middlegame[piece][start]
    endgame += own_endgame[new_piece][end] - own_endgame[piece][start]
    if promotion:
        phase += LETTER_PHASES[promotion]
    if start < end:
        board = board[:start] + "." + board[start + 1:end] + new_piece + board[end + 1:]
    else:
        board = board[:end] + new_piece + board[end + 1:start] + "." + board[start + 1:]
    if captured != ".":
        enemy = captured.upper()
        middlegame += MIDDLEGAME_SCORE[not color][enemy][119 - end]
        endgame += ENDGAME_SCORE[not color][enemy][119 - end]
        phase -= LETTER_PHASES[enemy]
        if end in their_castling:
            their_castling = tuple(square for square in their_castling if square != end)
    next_en_passant = 0
    if piece == "P":
        if end == en_passant:
            captured_square = end + SOUTH
            board = place(board, captured_square, ".")
            middlegame += MIDDLEGAME_SCORE[not color]["P"][119 - captured_square]
            endgame += ENDGAME_SCORE[not color]["P"][119 - captured_square]
        elif start - end == 20:
            next_en_passant = start + NORTH
    elif piece == "K":
        own_castling = ()
        if abs(end - start) == 2:
            rook_start = RIGHT_ROOK_SQUARE if end > start else LEFT_ROOK_SQUARE
            rook_end = (start + end) // 2
            board = place(place(board, rook_start, "."), rook_end, "R")
            middlegame += own_middlegame["R"][rook_end] - own_middlegame["R"][rook_start]
            endgame += own_endgame["R"][rook_end] - own_endgame["R"][rook_start]
    elif start in own_castling:
        own_castling = tuple(square for square in own_castling if square != start)
    return (board[::-1].swapcase(), -middlegame, -endgame, phase, turn_squares(their_castling), turn_squares(own_castling),
            119 - next_en_passant if next_en_passant else 0, not color)


def place(board, square, letter):
    """The board string with one square changed."""
    return board[:square] + letter + board[square + 1:]


def turn_squares(squares):
    """Castling rook squares as seen by the other side."""
    if not squares:
        return ()
    return tuple(sorted(119 - square for square in squares))


def pseudo_legal_moves(position, captures_only=False):
    """Every move of the side to move except castling, ignoring whether it leaves our king in check.

    With captures_only, only captures and promotions to a queen (the moves quiescence search follows).
    """
    board, en_passant = position[0], position[6]
    moves = []
    append = moves.append
    for start, piece in own_pieces(board):
        if piece == "P":
            for end in (start + NORTH + WEST, start + NORTH + EAST):
                if board[end].islower() or end == en_passant:
                    add_pawn_moves(moves, start, end)
            if board[start + NORTH] == ".":
                if not captures_only:
                    add_pawn_moves(moves, start, start + NORTH)
                    if start > 80 and board[start + 2 * NORTH] == ".":
                        append((start, start + 2 * NORTH, ""))
                elif start + NORTH < 30:
                    append((start, start + NORTH, "Q"))  # a promotion changes the position as much as a capture
        elif piece == "N" or piece == "K":
            for step in KNIGHT_STEPS if piece == "N" else KING_STEPS:
                target = board[start + step]
                if target.islower() or (target == "." and not captures_only):
                    append((start, start + step, ""))
        else:
            for step in SLIDING_STEPS[piece]:
                end = start + step
                while board[end] == ".":
                    if not captures_only:
                        append((start, end, ""))
                    end += step
                if board[end].islower():
                    append((start, end, ""))
    return moves


def own_pieces(board):
    """(square, letter) of every piece of the side to move, found by scanning the string for each letter."""
    pieces = []
    for letter in "PNBRQK":
        square = board.find(letter)
        while square != -1:
            pieces.append((square, letter))
            square = board.find(letter, square + 1)
    return pieces


def add_pawn_moves(moves, start, end):
    """A pawn move, or the four promotions when it reaches the far rank."""
    if end < 30:
        for promotion in PROMOTIONS:
            moves.append((start, end, promotion))
    else:
        moves.append((start, end, ""))


def castling_moves(position):
    """Castling moves: the squares between king and rook are empty and the king never crosses an attack."""
    board, own_castling = position[0], position[4]
    moves = []
    king = board.find("K")
    for rook in own_castling:
        step = 1 if rook > king else -1
        if board[rook] != "R" or any(board[square] != "." for square in range(king + step, rook, step)):
            continue
        if not any(is_attacked(board, king + step * distance) for distance in range(3)):
            moves.append((king, king + 2 * step, ""))
    return moves


def is_attacked(board, square, by_opponent=True):
    """True if the opponent (or, with by_opponent=False, the side to move) attacks the square."""
    pawn, knight, king, straight, diagonal, pawn_steps = ATTACKERS[by_opponent]
    for step in pawn_steps:
        if board[square + step] == pawn:
            return True
    for step in KNIGHT_STEPS:
        if board[square + step] == knight:
            return True
    for step in KING_STEPS:
        if board[square + step] == king:
            return True
    for steps, sliders in ((STRAIGHT_STEPS, straight), (DIAGONAL_STEPS, diagonal)):
        for step in steps:
            end = square + step
            while board[end] == ".":
                end += step
            if board[end] in sliders:
                return True
    return False


def in_check(position):
    """True if the side to move is in check."""
    board = position[0]
    return is_attacked(board, board.find("K"))


def left_king_in_check(child):
    """True if the move that led to `child` left the mover's own king attacked, i.e. was illegal."""
    board = child[0]
    return is_attacked(board, board.find("k"), by_opponent=False)


def is_legal(position, move, child, king, checked):
    """True if the move does not leave our king attacked.

    Only a king move, a move out of check, an en-passant capture or a move by a piece standing on a line
    with our king can expose the king; every other move is legal without looking at attacks.
    """
    start, end = move[0], move[1]
    if start == king or checked or ALIGNED_WITH[king][start] or (end == position[6] and position[0][start] == "P"):
        return not left_king_in_check(child)
    return True


def has_legal_move(position):
    """True if the side to move has at least one legal move."""
    king, checked = position[0].find("K"), in_check(position)
    for move in pseudo_legal_moves(position):
        if is_legal(position, move, make_move(position, move), king, checked):
            return True
    return False


def next_halfmove_clock(position, move, halfmove_clock):
    """The fifty-move counter after the move: reset by pawn moves and captures."""
    board = position[0]
    return 0 if board[move[0]] == "P" or board[move[1]] != "." else halfmove_clock + 1


def iterative_deepening(board, deadline, max_depth, soft_limit=None, extended_deadline=None):
    """Search depth 1, 2, 3, ... and keep the best move of the last completed depth.

    If time runs out inside a depth, a root move that already proved better at that depth is used.
    If the best move's score drops sharply at a new depth, the search may run until extended_deadline.
    Returns a python-chess move.
    """
    search_clock["deadline"] = deadline
    search_clock["nodes"] = 0
    if len(transposition_table) > MAX_TABLE_ENTRIES:
        transposition_table.clear()

    position = position_from_board(board)
    strategy["us"] = board.turn
    strategy["draw_value"] = BLACK_DRAW_VALUE if board.turn == chess.BLACK else -WHITE_DRAW_PENALTY
    root_moves = [uci_to_move(move.uci(), board.turn) for move in board.legal_moves]
    context = {"path": set(), "killers": {}, "history": {},
               "root_moves": root_moves, "root_order": None, "previous_score": None,
               "extended_deadline": extended_deadline, "halfmove_clock": board.halfmove_clock,
               "reduce_late_moves": board.turn == chess.WHITE}  # measured: helps as White, costs as Black

    best_move = order_moves(position, root_moves, None)[0]
    for depth in range(1, max_depth + 1):
        context["partial_best"] = None
        try:
            score, move = search_root(position, depth, context)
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
    return chess.Move.from_uci(move_to_uci(best_move, board.turn))


def search_root(position, depth, context):
    """Alpha-beta over the legal root moves at one depth, ordered by the previous depth's scores.

    Returns (score, best move).
    """
    moves = context["root_order"] or order_moves(position, context["root_moves"], None)
    alpha, beta = -INFINITY, INFINITY
    best_move = moves[0]
    scores = {}
    context["path"].add(position)
    try:
        for move in moves:
            halfmove_clock = next_halfmove_clock(position, move, context["halfmove_clock"])
            score = search_move(make_move(position, move), depth - 1, alpha, beta, 1, context, halfmove_clock,
                                move is moves[0])
            scores[move] = score
            if move is moves[0]:
                extend_if_score_drops(score, context)
            if score > alpha:
                alpha, best_move = score, move
                context["partial_best"] = move
    finally:
        context["path"].discard(position)
    context["root_order"] = sorted(moves, key=lambda move: scores[move], reverse=True)
    transposition_table[position] = (depth, alpha, "exact", best_move)
    return alpha, best_move


def extend_if_score_drops(score, context):
    """A critical move: if the previous best move now scores much worse, allow more time to find another."""
    previous = context["previous_score"]
    if previous is not None and context["extended_deadline"] is not None and score < previous - SCORE_DROP_MARGIN:
        search_clock["deadline"] = max(search_clock["deadline"], context["extended_deadline"])


def negamax(position, depth, alpha, beta, ply, context, halfmove_clock, allow_null=True):
    """Alpha-beta in negamax form: the score is from the side to move's point of view."""
    count_node()
    if is_search_draw(position, halfmove_clock, context["path"]):
        return draw_value(position)
    # Mate distance: no line from here can be better than mating next move or worse than being mated now.
    alpha = max(alpha, -MATE_SCORE + ply)
    beta = min(beta, MATE_SCORE - ply - 1)
    if alpha >= beta:
        return alpha
    checked = in_check(position)
    if checked and ply < MAX_DEPTH:
        depth += 1  # check extension: a king in check is never left at the search horizon
    if depth <= 0:
        return quiescence(position, alpha, beta, ply)

    original_alpha = alpha
    entry = transposition_table.get(position)
    table_move = None
    if entry is not None:
        entry_depth, entry_score, entry_flag, table_move = entry
        if entry_depth >= depth:
            entry_score = score_from_table(entry_score, ply)
            if entry_flag == "exact":
                return entry_score
            if entry_flag == "lower" and entry_score >= beta:
                return entry_score
            if entry_flag == "upper" and entry_score <= alpha:
                return entry_score

    # Forward pruning (not in check, not on the principal variation, away from mate scores).
    static_score = None
    pv_node = beta - alpha > 1
    if not checked and not pv_node and abs(beta) < MATE_THRESHOLD:
        if depth <= REVERSE_FUTILITY_DEPTH:
            static_score = evaluate_position(position)
            if static_score - REVERSE_FUTILITY_MARGIN * depth >= beta:
                return static_score  # reverse futility: far ahead even if the opponent gains a lot
        if allow_null and NULL_MOVE_MIN_DEPTH and depth >= NULL_MOVE_MIN_DEPTH and has_pieces(position[0]):
            if static_score is None:
                static_score = evaluate_position(position)
            if static_score >= beta:
                reduction = NULL_MOVE_REDUCTION + (1 if depth >= 7 else 0)
                score = -negamax(null_move(position), depth - 1 - reduction, -beta, -beta + 1, ply + 1, context,
                                 halfmove_clock + 1, False)
                if score >= beta:
                    return beta if score >= MATE_THRESHOLD else score  # passing is already good enough
    futile = False
    if not checked and not pv_node and depth <= FUTILITY_DEPTH and abs(alpha) < MATE_THRESHOLD:
        if static_score is None:
            static_score = evaluate_position(position)
        futile = static_score + FUTILITY_MARGINS[depth] <= alpha
    late_move_limit = 0
    if LATE_MOVE_PRUNING and reduce_late_moves_as_white(context) and not checked and not pv_node and depth < len(LATE_MOVE_COUNTS):
        late_move_limit = LATE_MOVE_COUNTS[depth]

    moves = pseudo_legal_moves(position)
    if not checked:
        moves += castling_moves(position)
    best_score, best_move = -INFINITY, None
    legal_count = 0
    context["path"].add(position)
    try:
        killers = context["killers"].setdefault(ply, [])
        reduce_late_moves = context["reduce_late_moves"]
        king = position[0].find("K")
        for move in order_moves(position, moves, table_move, killers, context["history"]):
            child = make_move(position, move)
            if not is_legal(position, move, child, king, checked):
                continue
            legal_count += 1
            if (futile and legal_count > 1 and not move[2] and not is_capture(position, move)
                    and not in_check(child)):
                continue  # futility: this quiet move cannot bring the score up to alpha
            if (late_move_limit and legal_count > late_move_limit and not move[2] and not is_capture(position, move)
                    and move not in killers and not in_check(child)):
                continue  # late move pruning: late quiet moves near the leaves are rarely best
            reduction = 0
            if (reduce_late_moves and depth >= LMR_MIN_DEPTH and legal_count > LMR_FULL_DEPTH_MOVES
                    and not checked and not move[2] and not is_capture(position, move)
                    and move not in killers and not in_check(child)):
                reduction = 1  # late quiet move: try one ply less first
            score = search_move(child, depth - 1, alpha, beta, ply + 1, context,
                                next_halfmove_clock(position, move, halfmove_clock), legal_count == 1, reduction)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                if not is_capture(position, move):
                    remember_quiet_cutoff(move, depth, killers, context["history"], position[7])
                break
    finally:
        context["path"].discard(position)

    if legal_count == 0:
        return -MATE_SCORE + ply if checked else draw_value(position)
    if best_score <= original_alpha:
        flag = "upper"
    elif best_score >= beta:
        flag = "lower"
    else:
        flag = "exact"
    transposition_table[position] = (depth, score_for_table(best_score, ply), flag, best_move)
    return best_score


def reduce_late_moves_as_white(context):
    """The extra pruning of late moves (LMR, late move pruning, delta pruning) is used only when we play White."""
    return context["reduce_late_moves"]


def null_move(position):
    """The same position with the other side to move (we pass): the board turned around, no en passant."""
    board, middlegame, endgame, phase, own_castling, their_castling, _, color = position
    return (board[::-1].swapcase(), -middlegame, -endgame, phase, turn_squares(their_castling),
            turn_squares(own_castling), 0, not color)


def has_pieces(board):
    """True if the side to move has a knight, bishop, rook or queen (with only pawns, passing can be best: zugzwang)."""
    return "N" in board or "B" in board or "R" in board or "Q" in board


def score_for_table(score, ply):
    """Mate scores are stored as distance to mate from this position, so they stay right wherever it recurs."""
    if score > MATE_THRESHOLD:
        return score + ply
    if score < -MATE_THRESHOLD:
        return score - ply
    return score


def score_from_table(score, ply):
    """The stored score turned back into a score counted from the root."""
    if score > MATE_THRESHOLD:
        return score - ply
    if score < -MATE_THRESHOLD:
        return score + ply
    return score


def search_move(child, depth, alpha, beta, ply, context, halfmove_clock, first, reduction=0):
    """Score the move that led to `child` for the side that played it, with alpha-beta.

    Thanks to move ordering the first move is usually the best, so every later move only has to be
    shown not to beat alpha. A minimal window (alpha, alpha + 1) proves that much more cheaply; only
    if the proof fails is the move searched again with the full window. A late quiet move (reduction > 0)
    is first tested with less depth and only searched at full depth if it still seems to beat alpha.
    """
    if first:
        return -negamax(child, depth, -beta, -alpha, ply, context, halfmove_clock)
    if reduction:
        score = -negamax(child, depth - reduction, -alpha - 1, -alpha, ply, context, halfmove_clock)
        if score <= alpha:
            return score
    score = -negamax(child, depth, -alpha - 1, -alpha, ply, context, halfmove_clock)
    if alpha < score < beta:
        score = -negamax(child, depth, -beta, -alpha, ply, context, halfmove_clock)
    return score


def quiescence(position, alpha, beta, ply):
    """Keep searching captures and queen promotions (or check evasions) until the position is quiet, then evaluate."""
    count_node()
    board = position[0]
    if insufficient_material(board):
        return draw_value(position)
    checked = in_check(position)
    if checked:
        moves = pseudo_legal_moves(position)
        best_score = -MATE_SCORE + ply  # stays if no evasion is legal: checkmate
    else:
        if own_piece_count(board) <= LEAF_STALEMATE_PIECES and not has_legal_move(position):
            return draw_value(position)
        # Stand pat: the side to move may decline every capture and keep the static score.
        best_score = evaluate_position(position)
        if best_score >= beta:
            return best_score
        alpha = max(alpha, best_score)
        moves = pseudo_legal_moves(position, captures_only=True)

    delta_ok = (DELTA_MARGIN and strategy["us"] == chess.WHITE and not checked
                and min(position[3], FULL_PHASE) > DELTA_MIN_PHASE)
    king = board.find("K")
    for move in order_moves(position, moves, None):
        if delta_ok and not move[2]:
            victim = board[move[1]]
            gain = LETTER_VALUES[victim.upper()] if victim != "." else LETTER_VALUES["P"]
            if best_score + gain + DELTA_MARGIN <= alpha:
                continue  # delta pruning: even winning this piece cannot reach alpha
        child = make_move(position, move)
        if not is_legal(position, move, child, king, checked):
            continue
        score = -quiescence(child, -beta, -alpha, ply + 1)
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


def draw_value(position):
    """Score of a draw for the side to move: we want draws as Black and avoid them as White."""
    value = strategy["draw_value"]
    return value if position[7] == strategy["us"] else -value


def is_search_draw(position, halfmove_clock, path):
    """Draws inside the search: fifty moves, too little material, or any repeated position."""
    if halfmove_clock >= 100 or insufficient_material(position[0]):
        return True
    return position in game_position_keys or position in path


def insufficient_material(board):
    """Only kings, or kings and a single knight or bishop: nobody can mate."""
    for letter in "PpRrQq":
        if letter in board:
            return False
    return board.count("N") + board.count("n") + board.count("B") + board.count("b") <= 1


def own_piece_count(board):
    """Number of pieces (king included) of the side to move."""
    count = board.count
    return count("P") + count("N") + count("B") + count("R") + count("Q") + count("K")


def is_capture(position, move):
    """True if the move captures a piece, en passant included."""
    board = position[0]
    return board[move[1]] != "." or (board[move[0]] == "P" and move[1] == position[6])


def remember_quiet_cutoff(move, depth, killers, history, color):
    """A quiet move caused a cutoff: keep it as a killer for this ply and raise its history score."""
    if move not in killers:
        killers.insert(0, move)
        del killers[KILLERS_PER_PLY:]
    key = (color, move[0], move[1])
    history[key] = history.get(key, 0) + depth * depth


def order_moves(position, moves, table_move, killers=(), history=None):
    """Table move first, then captures by MVV-LVA and promotions, then killer moves, then quiet moves
    that caused many cutoffs earlier in this search (history) or improve the piece's square."""
    board, en_passant, color = position[0], position[6], position[7]

    def priority(move):
        if move == table_move:
            return 100000
        if move in killers:
            return 1000
        start, end, promotion = move
        victim = board[end]
        en_passant_capture = board[start] == "P" and end == en_passant
        if history is not None and not promotion and victim == "." and not en_passant_capture:
            table = MIDDLEGAME_SCORE[color][board[start]]
            gain = table[end] - table[start]  # quiet moves that improve the piece's square come first
            return min(history.get((color, start, end), 0) + gain, MAX_HISTORY_PRIORITY)
        score = 0
        if victim != ".":
            score += 10 * LETTER_VALUES[victim.upper()] - LETTER_VALUES[board[start]] + 10000
        elif en_passant_capture:
            score += 10 * LETTER_VALUES["P"] - LETTER_VALUES["P"] + 10000
        if promotion:
            score += LETTER_VALUES[promotion] + 5000
        return score

    return sorted(moves, key=priority, reverse=True)


def evaluate_position(position):
    """Weighted sum of features from the side to move's point of view.

    The middlegame and endgame scores are blended by the game phase, so the weights shift smoothly
    from middlegame to endgame values as pieces come off the board.
    """
    board, middlegame, endgame, phase = position[0], position[1], position[2], min(position[3], FULL_PHASE)
    sign = 1 if position[7] == chess.WHITE else -1
    # Blend from White's point of view so that both colours round the same way.
    score = sign * ((sign * middlegame * phase + sign * endgame * (FULL_PHASE - phase)) // FULL_PHASE)
    if board.count("B") >= 2:
        score += BISHOP_PAIR_BONUS
    if board.count("b") >= 2:
        score -= BISHOP_PAIR_BONUS
    score += cached_pawn_structure(board) + king_shelter(board) * phase // FULL_PHASE
    if abs(score) > MOPUP_MIN_ADVANTAGE and phase <= MOPUP_MAX_PHASE:
        score += mop_up(board, score > 0)
    if BLACK_SIMPLIFY_BONUS and strategy["us"] == chess.BLACK:
        bonus = BLACK_SIMPLIFY_BONUS * (FULL_PHASE - phase)  # as Black, fewer pieces mean a safer draw
        score += bonus if position[7] == chess.BLACK else -bonus
    return score


def evaluate_board(board):
    """Weighted sum of features from White's point of view for a python-chess board, without game-over checks."""
    score = evaluate_position(position_from_board(board))
    return score if board.turn == chess.WHITE else -score


def king_shelter(board):
    """Own pawns on the three files in front of each king, from the side to move's point of view."""
    score = 0
    king = board.find("K")
    for distance, bonus in zip((1, 2), KING_SHIELD_BONUS):
        for step in (NORTH + WEST, NORTH, NORTH + EAST):
            if board[king + step + (distance - 1) * NORTH] == "P":
                score += bonus
    king = board.find("k")
    for distance, bonus in zip((1, 2), KING_SHIELD_BONUS):
        for step in (SOUTH + WEST, SOUTH, SOUTH + EAST):
            if board[king + step + (distance - 1) * SOUTH] == "p":
                score -= bonus
    return score


def mop_up(board, we_are_winning):
    """In a won endgame, drive the losing king to the edge and bring the winning king closer."""
    strong, weak = (board.find("K"), board.find("k")) if we_are_winning else (board.find("k"), board.find("K"))
    distance = abs(strong % 10 - weak % 10) + abs(strong // 10 - weak // 10)
    row, file = divmod(weak, 10)
    centre_distance = max(3 - (file - 1), (file - 1) - 4) + max(3 - (row - 2), (row - 2) - 4)
    bonus = MOPUP_EDGE_BONUS * centre_distance + MOPUP_APPROACH_BONUS * (14 - distance)
    return bonus if we_are_winning else -bonus


def cached_pawn_structure(board):
    """Pawn structure from the side to move's point of view, computed once per pawn placement."""
    key = board.translate(PAWN_KEY_TABLE)
    score = pawn_structure_cache.get(key)
    if score is None:
        if len(pawn_structure_cache) > MAX_PAWN_CACHE_ENTRIES:
            pawn_structure_cache.clear()
        score = pawn_structure(key)
        pawn_structure_cache[key] = score
    return score


def pawn_structure(board):
    """Bonus for passed pawns, penalties for doubled and isolated pawns (side to move minus opponent)."""
    own = [index for index in BOARD_INDICES if board[index] == "P"]
    enemy = [index for index in BOARD_INDICES if board[index] == "p"]
    own_files, enemy_files = [0] * 10, [0] * 10
    for index in own:
        own_files[index % 10] += 1
    for index in enemy:
        enemy_files[index % 10] += 1
    score = 0
    for index in own:
        row, file = divmod(index, 10)
        if not own_files[file - 1] and not own_files[file + 1]:
            score -= ISOLATED_PAWN_PENALTY
        if not any(other // 10 < row and abs(other % 10 - file) <= 1 for other in enemy):
            score += PASSED_PAWN_BONUS[9 - row]
    for index in enemy:
        row, file = divmod(index, 10)
        if not enemy_files[file - 1] and not enemy_files[file + 1]:
            score += ISOLATED_PAWN_PENALTY
        if not any(other // 10 > row and abs(other % 10 - file) <= 1 for other in own):
            score -= PASSED_PAWN_BONUS[row - 2]
    for file in range(1, 9):
        if own_files[file] > 1:
            score -= DOUBLED_PAWN_PENALTY * (own_files[file] - 1)
        if enemy_files[file] > 1:
            score += DOUBLED_PAWN_PENALTY * (enemy_files[file] - 1)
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


# Opening book for this colour, built offline from our own agent (decision log 30).
BOOK = {
    'r1bq1rk1/ppppbppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w - -': 'f1e1',
    'r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -': 'c2c3',
    'r1bqk2r/1pppbppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 w kq -': 'f1e1',
    'r1bqk2r/2p1bppp/p1np1n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w kq -': 'c2c3',
    'r1bqk2r/2ppbppp/p1n2n2/1p2p3/B3P3/5N2/PPPP1PPP/RNBQR1K1 w kq -': 'a4b3',
    'r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQK2R w KQkq -': 'e1g1',
    'r1bqk2r/pppp1ppp/2n2n2/1B2p3/1b2P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq -': 'e1g1',
    'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq -': 'd2d3',
    'r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq -': 'e1g1',
    'r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq -': 'e1g1',
    'r1bqkb1r/p1pp1ppp/2p2n2/8/4P3/8/PPP2PPP/RNBQKB1R w KQkq -': 'e4e5',
    'r1bqkb1r/pp1p1ppp/2n2n2/4p3/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq -': 'd4b5',
    'r1bqkb1r/pp1ppppp/2n2n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq -': 'b1c3',
    'r1bqkb1r/ppp2ppp/2n2n2/3pp3/2P5/2N2NP1/PP1PPP1P/R1BQKB1R w KQkq -': 'c4d5',
    'r1bqkb1r/ppp2ppp/2n5/3np3/8/2N2NP1/PP1PPP1P/R1BQKB1R w KQkq -': 'f1g2',
    'r1bqkb1r/ppp2ppp/2pn4/4p3/3P4/5N2/PPP2PPP/RNBQ1RK1 w kq -': 'd4e5',
    'r1bqkb1r/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq -': 'e1g1',
    'r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -': 'd2d3',
    'r1bqkb1r/pppp1ppp/2n2n2/4p3/2P5/2N2N2/PP1PPPPP/R1BQKB1R w KQkq -': 'g2g3',
    'r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq -': 'f1b5',
    'r1bqkb1r/pppp1ppp/2n2n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq -': 'd4c6',
    'r1bqkb1r/pppp1ppp/2n2n2/8/4P3/4Q3/PPP2PPP/RNB1KBNR w KQkq -': 'b1c3',
    'r1bqkb1r/pppp1ppp/2n5/1B2p3/4n3/5N2/PPPP1PPP/RNBQ1RK1 w kq -': 'd2d4',
    'r1bqkb1r/pppp1ppp/2nn4/1B2p3/3P4/5N2/PPP2PPP/RNBQ1RK1 w kq -': 'b5c6',
    'r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq -': 'b5a4',
    'r1bqkbnr/pp1p1ppp/2n1p3/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq -': 'b1c3',
    'r1bqkbnr/pp1ppp1p/2n3p1/2p5/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq -': 'd2d4',
    'r1bqkbnr/pp1ppp1p/2n3p1/8/3pP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq -': 'f3d4',
    'r1bqkbnr/pp1ppppp/2n5/2p5/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq -': 'g1f3',
    'r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'd2d4',
    'r1bqkbnr/pp1ppppp/2n5/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f3d4',
    'r1bqkbnr/pp3ppp/2n1p3/2ppP3/3P4/2P5/PP3PPP/RNBQKBNR w KQkq -': 'g1f3',
    'r1bqkbnr/ppp1pppp/2n5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'b1c3',
    'r1bqkbnr/ppp1pppp/2n5/8/3Pp3/2N5/PPP2PPP/R1BQKBNR w KQkq -': 'd4d5',
    'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'f1b5',
    'r1bqkbnr/pppp1ppp/2n5/4p3/8/1P6/PBPPPPPP/RN1QKBNR w KQkq -': 'e2e3',
    'r1bqkbnr/pppp1ppp/2n5/8/3QP3/8/PPP2PPP/RNB1KBNR w KQkq -': 'd4e3',
    'r1bqkbnr/pppp1ppp/2n5/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f3d4',
    'r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rn1qk2r/pbppbppp/1p2pn2/8/2PP4/5NP1/PP2PPBP/RNBQK2R w KQkq -': 'e1g1',
    'rn1qkb1r/pbpp1ppp/1p2pn2/8/2PP4/5NP1/PP2PP1P/RNBQKB1R w KQkq -': 'f1g2',
    'rn1qkb1r/pp2pppp/2p2n2/5b2/P1pP4/2N2N2/1P2PPPP/R1BQKB1R w KQkq -': 'e2e3',
    'rn1qkb1r/pp3ppp/2p1pn2/5b2/P1pP4/2N1PN2/1P3PPP/R1BQKB1R w KQkq -': 'f1c4',
    'rn1qkb1r/ppp1pppp/3p4/3nP3/3P2b1/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f1e2',
    'rn1qkbnr/pbpp1ppp/1p2p3/8/3PP3/3B4/PPP2PPP/RNBQK1NR w KQkq -': 'g1f3',
    'rn1qkbnr/pbpppppp/1p6/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'f1d3',
    'rn1qkbnr/pp2ppp1/2p3bp/8/3P3P/6N1/PPP2PP1/R1BQKBNR w KQkq -': 'g1f3',
    'rn1qkbnr/pp2pppp/2p3b1/8/3P4/6N1/PPP2PPP/R1BQKBNR w KQkq -': 'h2h4',
    'rn1qkbnr/pp2pppp/2p5/3pPb2/3P4/8/PPP2PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq -': 'e4g3',
    'rn1qkbnr/pp3ppp/2p1p3/3pPb2/3P4/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f1e2',
    'rnb1kb1r/ppp1pppp/5n2/q7/3P4/2N5/PPP2PPP/R1BQKBNR w KQkq -': 'g1f3',
    'rnb1kbnr/ppp1pppp/8/3q4/8/8/PPPP1PPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnb1kbnr/ppp1pppp/8/q7/8/2N5/PPPP1PPP/R1BQKBNR w KQkq -': 'd2d4',
    'rnbq1rk1/ppp1bppp/4pn2/3p2B1/2PP4/2N1P3/PP3PPP/R2QKBNR w KQ -': 'g1f3',
    'rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP3PPP/R1BQKB1R w KQ -': 'f1e2',
    'rnbq1rk1/ppp1ppbp/3p1np1/8/3PP3/2N2N2/PPP1BPPP/R1BQK2R w KQ -': 'e1g1',
    'rnbq1rk1/ppp2pbp/3p1np1/4p3/2PPP3/2N2N2/PP2BPPP/R1BQK2R w KQ -': 'e1g1',
    'rnbq1rk1/pppp1ppp/4pn2/8/1bPP4/2N5/PPQ1PPPP/R1B1KBNR w KQ -': 'a2a3',
    'rnbq1rk1/pppp1ppp/4pn2/8/2PP4/P1b5/1PQ1PPPP/R1B1KBNR w KQ -': 'c2c3',
    'rnbq1rk1/ppppb1pp/4pn2/5p2/3P4/5NP1/PPP1PPBP/RNBQ1RK1 w - -': 'c2c4',
    'rnbqk1nr/ppp1ppbp/3p2p1/8/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq -': 'g1f3',
    'rnbqk1nr/pppp1ppp/8/4p3/1b6/8/PBPPPPPP/RN1QKBNR w KQkq -': 'b2e5',
    'rnbqk1nr/ppppppbp/6p1/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqk2r/ppp1bppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR w KQkq -': 'e2e3',
    'rnbqk2r/ppp1bppp/4pn2/3p2B1/3PP3/2N5/PPP2PPP/R2QKBNR w KQkq -': 'e4e5',
    'rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq -': 'c1f4',
    'rnbqk2r/ppp1ppbp/3p1np1/8/2PPP3/2N5/PP3PPP/R1BQKBNR w KQkq -': 'g1f3',
    'rnbqk2r/ppp1ppbp/3p1np1/8/3PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq -': 'f1e2',
    'rnbqk2r/pppnbppp/4p3/3pP1B1/3P4/2N5/PPP2PPP/R2QKBNR w KQkq -': 'g5e7',
    'rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq -': 'd1c2',
    'rnbqk2r/ppppb1pp/4pn2/5p2/3P4/5NP1/PPP1PPBP/RNBQK2R w KQkq -': 'e1g1',
    'rnbqk2r/ppppppbp/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq -': 'e2e4',
    'rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq -': 'c1e3',
    'rnbqkb1r/1p3ppp/p2p1n2/4p3/3NP3/2N1B3/PPP2PPP/R2QKB1R w KQkq -': 'd4b3',
    'rnbqkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq -': 'g2g3',
    'rnbqkb1r/pp1p1ppp/2p2n2/4p3/2B1P3/3P4/PPP2PPP/RNBQK1NR w KQkq -': 'g1f3',
    'rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkb1r/pp1p1ppp/5n2/2pp4/2P5/2N5/PP2PPPP/R1BQKBNR w KQkq -': 'c4d5',
    'rnbqkb1r/pp1ppppp/5n2/2p5/2P5/5N2/PP1PPPPP/RNBQKB1R w KQkq -': 'b1c3',
    'rnbqkb1r/pp1ppppp/5n2/2p5/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -': 'd4d5',
    'rnbqkb1r/pp1ppppp/5n2/2p5/4P3/2P5/PP1P1PPP/RNBQKBNR w KQkq -': 'e4e5',
    'rnbqkb1r/pp1ppppp/8/2pnP3/8/2P5/PP1P1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkb1r/pp1ppppp/8/3nP3/3p4/2P5/PP3PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq -': 'b1c3',
    'rnbqkb1r/pp2pppp/2p2n2/8/2pP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq -': 'a2a4',
    'rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq -': 'b1c3',
    'rnbqkb1r/pp2pppp/5n2/2pp4/3P1B2/4P3/PPP2PPP/RN1QKBNR w KQkq -': 'c2c3',
    'rnbqkb1r/pp3ppp/4pn2/2p5/2BP4/4PN2/PP3PPP/RNBQK2R w KQkq -': 'e1g1',
    'rnbqkb1r/ppp1pp1p/3p1np1/8/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq -': 'c4d5',
    'rnbqkb1r/ppp1pp1p/6p1/3n4/3P4/2N5/PP2PPPP/R1BQKBNR w KQkq -': 'e2e4',
    'rnbqkb1r/ppp1pp1p/6p1/8/3PP3/2n5/PP3PPP/R1BQKBNR w KQkq -': 'b2c3',
    'rnbqkb1r/ppp1pppp/3p1n2/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkb1r/ppp1pppp/3p4/3nP3/3P4/8/PPP2PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/ppp1pppp/5n2/3P4/8/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkb1r/ppp1pppp/5n2/3p4/3P1B2/8/PPP1PPPP/RN1QKBNR w KQkq -': 'e2e3',
    'rnbqkb1r/ppp1pppp/5n2/3p4/3P4/2N5/PPP1PPPP/R1BQKBNR w KQkq -': 'c1g5',
    'rnbqkb1r/ppp1pppp/5n2/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq -': 'c2c4',
    'rnbqkb1r/ppp1pppp/5n2/3p4/5P2/5N2/PPPPP1PP/RNBQKB1R w KQkq -': 'e2e3',
    'rnbqkb1r/ppp1pppp/5n2/3p4/8/6P1/PPPPPPBP/RNBQK1NR w KQkq -': 'g1f3',
    'rnbqkb1r/ppp1pppp/5n2/8/2pP4/5N2/PP2PPPP/RNBQKB1R w KQkq -': 'e2e3',
    'rnbqkb1r/ppp1pppp/8/3n4/3P4/8/PPP2PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/ppp2ppp/3p1n2/4N3/4P3/8/PPPP1PPP/RNBQKB1R w KQkq -': 'e5f3',
    'rnbqkb1r/ppp2ppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq -': 'b1c3',
    'rnbqkb1r/ppp2ppp/3p4/8/4n3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'd2d4',
    'rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq -': 'c1g5',
    'rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq -': 'b1c3',
    'rnbqkb1r/ppp2ppp/4pn2/3p4/3P1B2/4P3/PPP2PPP/RN1QKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/ppp2ppp/4pn2/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq -': 'c1g5',
    'rnbqkb1r/ppp2ppp/4pn2/8/2pP4/4PN2/PP3PPP/RNBQKB1R w KQkq -': 'f1c4',
    'rnbqkb1r/ppp2ppp/5n2/3p4/3P4/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f1d3',
    'rnbqkb1r/ppp2ppp/8/3p4/3Pn3/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f1d3',
    'rnbqkb1r/pppp1ppp/4pn2/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq -': 'd2d3',
    'rnbqkb1r/pppp1ppp/5n2/4p3/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/pppp1ppp/5n2/4p3/4P3/3P4/PPP2PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'f3e5',
    'rnbqkb1r/pppp2pp/4pn2/5p2/3P4/6P1/PPP1PPBP/RNBQK1NR w KQkq -': 'g1f3',
    'rnbqkb1r/ppppp1pp/5n2/5p2/3P4/6P1/PPP1PP1P/RNBQKBNR w KQkq -': 'f1g2',
    'rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkb1r/pppppppp/5n2/8/2P5/8/PP1PPPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -': 'c2c4',
    'rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'e4e5',
    'rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq -': 'd2d4',
    'rnbqkb1r/pppppppp/8/3nP3/8/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/1ppp1ppp/p3p3/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/1ppppppp/p7/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/p1pppppp/1p6/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/pp1p1ppp/4p3/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'd2d4',
    'rnbqkbnr/pp1p1ppp/4p3/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f3d4',
    'rnbqkbnr/pp1p1ppp/8/2pPp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6': 'e2e4',
    'rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/pp1ppppp/8/2p5/2P5/8/PP1PPPPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -': 'd4d5',
    'rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/pp1ppppp/8/2p5/8/5N2/PPPPPPPP/RNBQKB1R w KQkq -': 'e2e4',
    'rnbqkbnr/pp2pppp/2p5/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkbnr/pp2pppp/2p5/8/3Pp3/2N5/PPP2PPP/R1BQKBNR w KQkq -': 'c3e4',
    'rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'd2d4',
    'rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f3d4',
    'rnbqkbnr/pp3ppp/4p3/2ppP3/3P4/8/PPP2PPP/RNBQKBNR w KQkq -': 'c2c3',
    'rnbqkbnr/ppp1pppp/3p4/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/ppp1pppp/3p4/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -': 'c2c4',
    'rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'e4d5',
    'rnbqkbnr/ppp1pppp/8/3p4/5P2/8/PPPPP1PP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/ppp1pppp/8/3p4/6P1/8/PPPPPP1P/RNBQKBNR w KQkq -': 'h2h3',
    'rnbqkbnr/ppp1pppp/8/3p4/7P/8/PPPPPPP1/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/ppp1pppp/8/3p4/8/2N5/PPPPPPPP/R1BQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/ppp1pppp/8/3p4/8/5N2/PPPPPPPP/RNBQKB1R w KQkq -': 'd2d4',
    'rnbqkbnr/ppp1pppp/8/3p4/8/6P1/PPPPPP1P/RNBQKBNR w KQkq -': 'f1g2',
    'rnbqkbnr/ppp1pppp/8/3p4/8/7N/PPPPPPPP/RNBQKB1R w KQkq -': 'g2g3',
    'rnbqkbnr/ppp1pppp/8/8/2pP4/8/PP2PPPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/ppp1pppp/8/8/3pP3/2N5/PPPP1PPP/R1BQKBNR w KQkq -': 'c3e2',
    'rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -': 'd2d4',
    'rnbqkbnr/ppp2ppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq -': 'f3d4',
    'rnbqkbnr/ppp2ppp/4p3/3p4/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkbnr/ppp2ppp/8/3P4/4pP2/8/PPPP2PP/RNBQKBNR w KQkq -': 'd2d3',
    'rnbqkbnr/ppp2ppp/8/3p4/3P4/8/PPP2PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/ppp2ppp/8/3pp3/4PP2/8/PPPP2PP/RNBQKBNR w KQkq -': 'e4d5',
    'rnbqkbnr/pppp1ppp/4p3/8/2P5/8/PP1PPPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkbnr/pppp1ppp/4p3/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -': 'c2c4',
    'rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/pppp1ppp/8/4p3/1P6/8/P1PPPPPP/RNBQKBNR w KQkq -': 'c1b2',
    'rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq -': 'b1c3',
    'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'g1f3',
    'rnbqkbnr/pppp1ppp/8/4p3/8/1P6/P1PPPPPP/RNBQKBNR w KQkq -': 'c1b2',
    'rnbqkbnr/pppp1ppp/8/4p3/8/2P5/PP1PPPPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/pppp1ppp/8/4p3/8/3P4/PPP1PPPP/RNBQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/pppp1ppp/8/4p3/8/4P3/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/pppp1ppp/8/4p3/8/7P/PPPPPPP1/RNBQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/pppp1ppp/8/4p3/8/N7/PPPPPPPP/R1BQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/pppp1ppp/8/4p3/8/P7/1PPPPPPP/RNBQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/pppp1ppp/8/4p3/P7/8/1PPPPPPP/RNBQKBNR w KQkq -': 'e2e4',
    'rnbqkbnr/pppp1ppp/8/8/3p4/2P5/PP2PPPP/RNBQKBNR w KQkq -': 'c3d4',
    'rnbqkbnr/pppp1ppp/8/8/3p4/4P3/PPP2PPP/RNBQKBNR w KQkq -': 'e3d4',
    'rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPP2PPP/RNBQKBNR w KQkq -': 'd1d4',
    'rnbqkbnr/ppppp1pp/8/5p2/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -': 'g2g3',
    'rnbqkbnr/pppppp1p/6p1/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -': 'd2d4',
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -': 'e2e4',
}
