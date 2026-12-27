"""Chess agent, variant C.

Overview
--------
Each player has only 5 seconds for a whole game, so speed is
everything. python-chess is used for the textbook functions
(`evaluate`, `minimax`, `alphabeta`), for parsing and as a safety net, but the
actual game search runs on a small purpose-built board representation:

* 10x12 "mailbox" board stored as a 120-character string. The board is always
  seen from the side to move (rotated by 180 degrees and case-swapped after
  every move), so move generation only needs to know how "white" moves.
  The idea of the rotated string board is borrowed from the open-source
  Sunfish engine; the code here is our own.
* The evaluation is a tapered piece-square-table (PST) sum that is updated
  incrementally on every move, so evaluating a leaf costs nothing.
* Search: iterative deepening negamax alpha-beta (principal variation search)
  with a transposition table, quiescence search, check extension, null-move
  pruning, late-move reductions, futility pruning, killer and history move
  ordering, repetition and material draw detection.
* A small opening book saves clock time in the first moves.

Public functions: act, evaluate, minimax, alphabeta.
"""
import random
import time

import chess

# =============================================================================
# 1. Board geometry
# =============================================================================
# Index = 10 * row + col. Rows 2..9 hold ranks 8..1, cols 1..8 hold files a..h.
# Everything else is padding (' '), so walking off the board is detected by a
# single character comparison.
N, E, S, W = -10, 1, 10, -1
KNIGHT_DIRS = (N + N + E, N + N + W, S + S + E, S + S + W, E + E + N, E + E + S, W + W + N, W + W + S)
DIAG_DIRS = (N + E, N + W, S + E, S + W)
ORTH_DIRS = (N, E, S, W)
ALL_DIRS = ORTH_DIRS + DIAG_DIRS
SLIDER_DIRS = {"B": DIAG_DIRS, "R": ORTH_DIRS, "Q": ALL_DIRS}
STEP_DIRS = {"N": KNIGHT_DIRS, "K": ALL_DIRS}


def _build_alignment():
    """ALIGN[k*120+i] = (direction, enemy sliders) if square i is on a line from k.

    Used for the cheap legality test: a non-king move can only expose its own
    king if it leaves a square that lies on a rank, file or diagonal of the king.
    """
    table = [None] * (120 * 120)
    for k in range(120):
        if not (2 <= k // 10 <= 9 and 1 <= k % 10 <= 8):
            continue
        for d in ALL_DIRS:
            sliders = "rq" if d in ORTH_DIRS else "bq"
            x = k + d
            while 2 <= x // 10 <= 9 and 1 <= x % 10 <= 8:
                table[k * 120 + x] = (d, sliders)
                x += d
    return table


ALIGN = _build_alignment()


def attacked(b, sq):
    """True if an enemy (lower-case) piece attacks square sq on board b."""
    for d in KNIGHT_DIRS:
        if b[sq + d] == "n":
            return True
    if b[sq - 11] == "p" or b[sq - 9] == "p":
        return True
    for d in DIAG_DIRS:
        k = sq + d
        c = b[k]
        if c == "k":
            return True
        while c == ".":
            k += d
            c = b[k]
        if c == "b" or c == "q":
            return True
    for d in ORTH_DIRS:
        k = sq + d
        c = b[k]
        if c == "k":
            return True
        while c == ".":
            k += d
            c = b[k]
        if c == "r" or c == "q":
            return True
    return False


# =============================================================================
# 2. Evaluation: tapered piece-square tables (PeSTO values)
# =============================================================================
# Tables are written from White's point of view, a8 first, h1 last.
# Values are the published PeSTO tables (Ronald Friederich), which were tuned
# on large game collections. Middlegame and endgame tables are blended by the
# game phase (24 = all pieces on the board, 0 = only kings and pawns).
MG_VALUE = {"P": 82, "N": 337, "B": 365, "R": 477, "Q": 1025, "K": 0}
EG_VALUE = {"P": 94, "N": 281, "B": 297, "R": 512, "Q": 936, "K": 0}
PHASE_WEIGHT = {"P": 0, "N": 1, "B": 1, "R": 2, "Q": 4, "K": 0}

MG_PST = {
    "P": (
        0, 0, 0, 0, 0, 0, 0, 0,
        98, 134, 61, 95, 68, 126, 34, -11,
        -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23,
        -27, -2, -5, 12, 17, 6, 10, -25,
        -26, -4, -4, -10, 3, 3, 33, -12,
        -35, -1, -20, -23, -15, 24, 38, -22,
        0, 0, 0, 0, 0, 0, 0, 0),
    "N": (
        -167, -89, -34, -49, 61, -97, -15, -107,
        -73, -41, 72, 36, 23, 62, 7, -17,
        -47, 60, 37, 65, 84, 129, 73, 44,
        -9, 17, 19, 53, 37, 69, 18, 22,
        -13, 4, 16, 13, 28, 19, 21, -8,
        -23, -9, 12, 10, 19, 17, 25, -16,
        -29, -53, -12, -3, -1, 18, -14, -19,
        -105, -21, -58, -33, -17, -28, -19, -23),
    "B": (
        -29, 4, -82, -37, -25, -42, 7, -8,
        -26, 16, -18, -13, 30, 59, 18, -47,
        -16, 37, 43, 40, 35, 50, 37, -2,
        -4, 5, 19, 50, 37, 37, 7, -2,
        -6, 13, 13, 26, 34, 12, 10, 4,
        0, 15, 15, 15, 14, 27, 18, 10,
        4, 15, 16, 0, 7, 21, 33, 1,
        -33, -3, -14, -21, -13, -12, -39, -21),
    "R": (
        32, 42, 32, 51, 63, 9, 31, 43,
        27, 32, 58, 62, 80, 67, 26, 44,
        -5, 19, 26, 36, 17, 45, 61, 16,
        -24, -11, 7, 26, 24, 35, -8, -20,
        -36, -26, -12, -1, 9, -7, 6, -23,
        -45, -25, -16, -17, 3, 0, -5, -33,
        -44, -16, -20, -9, -1, 11, -6, -71,
        -19, -13, 1, 17, 16, 7, -37, -26),
    "Q": (
        -28, 0, 29, 12, 59, 44, 43, 45,
        -24, -39, -5, 1, -16, 57, 28, 54,
        -13, -17, 7, 8, 29, 56, 47, 57,
        -27, -27, -16, -16, -1, 17, -2, 1,
        -9, -26, -9, -10, -2, -4, 3, -3,
        -14, 2, -11, -2, -5, 2, 14, 5,
        -35, -8, 11, 2, 8, 15, -3, 1,
        -1, -18, -9, 10, -15, -25, -31, -50),
    "K": (
        -65, 23, 16, -15, -56, -34, 2, 13,
        29, -1, -20, -7, -8, -4, -38, -29,
        -9, 24, 2, -16, -20, 6, 22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49, -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
        1, 7, -8, -64, -43, -16, 9, 8,
        -15, 36, 12, -54, 8, -28, 24, 14),
}

EG_PST = {
    "P": (
        0, 0, 0, 0, 0, 0, 0, 0,
        178, 173, 158, 134, 147, 132, 165, 187,
        94, 100, 85, 67, 56, 53, 82, 84,
        32, 24, 13, 5, -2, 4, 17, 17,
        13, 9, -3, -7, -7, -8, 3, -1,
        4, 7, -6, 1, 0, -5, -1, -8,
        13, 8, 8, 10, 13, 0, 2, -7,
        0, 0, 0, 0, 0, 0, 0, 0),
    "N": (
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25, -8, -25, -2, -9, -25, -24, -52,
        -24, -20, 10, 9, -1, -9, -19, -41,
        -17, 3, 22, 22, 22, 11, 8, -18,
        -18, -6, 16, 25, 16, 17, 4, -18,
        -23, -3, -1, 15, 10, -3, -20, -22,
        -42, -20, -10, -5, -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64),
    "B": (
        -14, -21, -11, -8, -7, -9, -17, -24,
        -8, -4, 7, -12, -3, -13, -4, -14,
        2, -8, 0, -1, -2, 6, 0, 4,
        -3, 9, 12, 9, 14, 10, 3, 2,
        -6, 3, 13, 19, 7, 10, -3, -9,
        -12, -3, 8, 10, 13, 3, -7, -15,
        -14, -18, -7, -1, 4, -9, -15, -27,
        -23, -9, -23, -5, -9, -16, -5, -17),
    "R": (
        13, 10, 18, 15, 12, 12, 8, 5,
        11, 13, 13, 11, -3, 3, 8, 3,
        7, 7, 7, 5, 4, -3, -5, -3,
        4, 3, 13, 1, 2, 1, -1, 2,
        3, 5, 8, 4, -5, -6, -8, -11,
        -4, 0, -5, -1, -7, -12, -8, -16,
        -6, -6, 0, 2, -9, -9, -11, -3,
        -9, 2, 3, -1, -5, -13, 4, -20),
    "Q": (
        -9, 22, 22, 27, 27, 19, 10, 20,
        -17, 20, 32, 41, 58, 25, 30, 0,
        -20, 6, 9, 49, 47, 35, 19, 9,
        3, 22, 24, 45, 57, 40, 57, 36,
        -18, 28, 19, 47, 31, 34, 39, 23,
        -16, -27, 15, 6, 9, 17, 10, 5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43, -5, -32, -20, -41),
    "K": (
        -74, -35, -18, -18, -11, 15, 4, -17,
        -12, 17, 14, 17, 17, 38, 23, 11,
        10, 17, 23, 15, 20, 45, 44, 13,
        -8, 22, 24, 27, 26, 33, 26, 3,
        -18, -4, 21, 24, 27, 23, 9, -11,
        -19, -3, 11, 21, 23, 16, 7, -9,
        -27, -11, 4, 13, 14, 4, -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43),
}

PIECES = "PNBRQK"
BOARD_SQUARES = [10 * (t // 8 + 2) + t % 8 + 1 for t in range(64)]  # table index -> mailbox


def _vflip(x):
    """Mirror a mailbox square vertically (a1 <-> a8), keeping the file."""
    return (11 - x // 10) * 10 + x % 10


def _center_distance(x):
    f, r = x % 10 - 1, 9 - x // 10
    return max(3 - f, f - 4) + max(3 - r, r - 4)


def _manhattan(x, y):
    return abs(x % 10 - y % 10) + abs(x // 10 - y // 10)


_TABLE_CACHE = {}


def build_tables(phase, mopup=None):
    """Blend the middlegame and endgame tables for one game phase.

    Returns [black_tables, white_tables]. Each maps a piece letter to a list of
    120 values indexed by the square *as seen by that side* (the board is
    rotated for Black). `mopup` = (winner_is_white, loser_king_square) adds the
    classic "drive the lone king to the edge" endgame knowledge.
    """
    key = (phase, mopup)
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    phase = max(0, min(24, phase))
    white_real, black_real = {}, {}
    for p in PIECES:
        w = [0] * 120
        for t, x in enumerate(BOARD_SQUARES):
            mg = MG_VALUE[p] + MG_PST[p][t]
            eg = EG_VALUE[p] + EG_PST[p][t]
            w[x] = (mg * phase + eg * (24 - phase)) // 24
        white_real[p] = w
        black_real[p] = [w[_vflip(x)] for x in range(120)]
    if mopup is not None:
        winner_white, loser_king = mopup
        loser_tab = [0] * 120
        winner_tab = [0] * 120
        for x in BOARD_SQUARES:
            loser_tab[x] = -25 * _center_distance(x)
            winner_tab[x] = -12 * _manhattan(x, loser_king)
        if winner_white:
            white_real["K"], black_real["K"] = winner_tab, loser_tab
        else:
            black_real["K"], white_real["K"] = winner_tab, loser_tab
    white_tables = white_real
    black_tables = {p: [black_real[p][119 - k] for k in range(120)] for p in PIECES}
    result = [black_tables, white_tables]
    if len(_TABLE_CACHE) > 64:
        _TABLE_CACHE.clear()
    _TABLE_CACHE[key] = result
    return result


TABLES = build_tables(24)


# =============================================================================
# 3. Positions and moves
# =============================================================================
# A position is a tuple (board, score, castling, ep, white):
#   board     120-char string seen from the side to move (upper case = ours)
#   score     incremental PST evaluation from the side to move's point of view
#   castling  bits: 1 our king side, 2 our queen side, 4 their king side, 8 their queen side
#   ep        en-passant target square (0 if none), in the mover's coordinates
#   white     True if White is to move
# A move is (from, to, promotion) in the mover's coordinates.

def _castle_masks(white):
    """Castling bits that survive when a move leaves (from) or lands on (to) a square."""
    frm = [15] * 120
    to = [15] * 120
    king, rk, rq = (95, 98, 91) if white else (94, 91, 98)
    frm[king] &= ~3
    frm[rk] &= ~1
    frm[rq] &= ~2
    their_rk = 119 - (91 if white else 98)
    their_rq = 119 - (98 if white else 91)
    to[their_rk] &= ~4
    to[their_rq] &= ~8
    return frm, to


CASTLE_FROM = [_castle_masks(False)[0], _castle_masks(True)[0]]
CASTLE_TO = [_castle_masks(False)[1], _castle_masks(True)[1]]

# (bit, king from, king to, rook square, squares that must be empty, squares that must be safe)
CASTLE_MOVES = [
    ((1, 94, 92, 91, (93, 92), (94, 93, 92)), (2, 94, 96, 98, (95, 96, 97), (94, 95, 96))),
    ((1, 95, 97, 98, (96, 97), (95, 96, 97)), (2, 95, 93, 91, (94, 93, 92), (95, 94, 93))),
]


def gen_moves(board, ep):
    """All pseudo-legal moves except castling."""
    moves = []
    append = moves.append
    for i, p in enumerate(board):
        if not p.isupper():
            continue
        if p == "P":
            j = i - 10
            if board[j] == ".":
                if j < 30:
                    append((i, j, "Q"))
                    append((i, j, "N"))
                    append((i, j, "R"))
                    append((i, j, "B"))
                else:
                    append((i, j, ""))
                    if i > 80 and board[j - 10] == ".":
                        append((i, j - 10, ""))
            for j in (i - 11, i - 9):
                if board[j].islower() or j == ep:
                    if j < 30:
                        append((i, j, "Q"))
                        append((i, j, "N"))
                        append((i, j, "R"))
                        append((i, j, "B"))
                    else:
                        append((i, j, ""))
        elif p == "N" or p == "K":
            for d in STEP_DIRS[p]:
                j = i + d
                q = board[j]
                if q == "." or q.islower():
                    append((i, j, ""))
        else:
            for d in SLIDER_DIRS[p]:
                j = i + d
                while True:
                    q = board[j]
                    if q == ".":
                        append((i, j, ""))
                        j += d
                    else:
                        if q.islower():
                            append((i, j, ""))
                        break
    return moves


def gen_captures(board, ep):
    """Captures and queen promotions only (for quiescence search)."""
    moves = []
    append = moves.append
    for i, p in enumerate(board):
        if not p.isupper():
            continue
        if p == "P":
            for j in (i - 11, i - 9):
                if board[j].islower() or j == ep:
                    append((i, j, "Q" if j < 30 else ""))
            if i < 40 and board[i - 10] == ".":
                append((i, i - 10, "Q"))
        elif p == "N" or p == "K":
            for d in STEP_DIRS[p]:
                if board[i + d].islower():
                    append((i, i + d, ""))
        else:
            for d in SLIDER_DIRS[p]:
                j = i + d
                q = board[j]
                while q == ".":
                    j += d
                    q = board[j]
                if q.islower():
                    append((i, j, ""))
    return moves


def castling_moves(board, cas, white):
    """Legal castling moves (the side to move is known not to be in check)."""
    out = []
    for bit, kf, kt, rook, empty, safe in CASTLE_MOVES[white]:
        if cas & bit and board[kf] == "K" and board[rook] == "R":
            if all(board[x] == "." for x in empty) and not any(attacked(board, x) for x in safe):
                out.append((kf, kt, ""))
    return out


def make(pos, m, ksq, in_check):
    """Play move m. Returns the new (rotated) position, or None if it is illegal.

    ksq is our king's square; ksq == 0 skips the legality test (used when
    replaying moves that are already known to be legal).
    """
    board, score, cas, ep, white = pos
    i, j, prom = m
    p = board[i]
    q = board[j]
    tables = TABLES
    mine = tables[white]
    tp = mine[p]
    s = score + tp[j] - tp[i]
    if q != ".":
        s += tables[not white][q.upper()][119 - j]
    b = board[:i] + "." + board[i + 1:]
    b = b[:j] + p + b[j + 1:]
    new_ep = 0
    if p == "P":
        if prom:
            s += mine[prom][j] - tp[j]
            b = b[:j] + prom + b[j + 1:]
        elif j == ep:
            c = j + 10
            s += tables[not white]["P"][119 - c]
            b = b[:c] + "." + b[c + 1:]
        elif i - j == 20 and (b[j - 1] == "p" or b[j + 1] == "p"):
            new_ep = 109 - j
    elif p == "K" and (j - i == 2 or i - j == 2):
        rf = 98 if j > i else 91
        rt = (i + j) // 2
        tr = mine["R"]
        s += tr[rt] - tr[rf]
        b = b[:rf] + "." + b[rf + 1:]
        b = b[:rt] + "R" + b[rt + 1:]
    if cas:
        cas &= CASTLE_FROM[white][i] & CASTLE_TO[white][j]
    if ksq:
        if p == "K":
            if attacked(b, j):
                return None
        elif in_check or (p == "P" and j == ep):
            if attacked(b, ksq):
                return None
        else:
            line = ALIGN[ksq * 120 + i]
            if line is not None:
                d, sliders = line
                k = ksq + d
                c = b[k]
                while c == ".":
                    k += d
                    c = b[k]
                if c in sliders:
                    return None
    return (b[::-1].swapcase(), -s, ((cas & 3) << 2) | (cas >> 2), new_ep, not white)


def null_move(pos):
    board, score, cas, _ep, white = pos
    return (board[::-1].swapcase(), -score, ((cas & 3) << 2) | (cas >> 2), 0, not white)


def static_score(board, white):
    """PST score from scratch (side to move's view)."""
    mine, theirs = TABLES[white], TABLES[not white]
    s = 0
    for i, p in enumerate(board):
        if p.isupper():
            s += mine[p][i]
        elif p.islower():
            s -= theirs[p.upper()][119 - i]
    return s


def from_fen(fen):
    parts = fen.split()
    cells = [" "] * 120
    for r, row in enumerate(parts[0].split("/")):
        c = 1
        for ch in row:
            if ch.isdigit():
                for _ in range(int(ch)):
                    cells[(r + 2) * 10 + c] = "."
                    c += 1
            else:
                cells[(r + 2) * 10 + c] = ch
                c += 1
    board = "".join(cells)
    white = parts[1] == "w"
    rights = parts[2] if len(parts) > 2 else "-"
    ep_text = parts[3] if len(parts) > 3 else "-"
    ep = 0 if ep_text == "-" else square_index(ep_text)
    if white:
        cas = ("K" in rights) | ("Q" in rights) << 1 | ("k" in rights) << 2 | ("q" in rights) << 3
    else:
        board = board[::-1].swapcase()
        cas = ("k" in rights) | ("q" in rights) << 1 | ("K" in rights) << 2 | ("Q" in rights) << 3
        ep = 119 - ep if ep else 0
    return (board, static_score(board, white), cas, ep, white)


def square_index(name):
    """'e4' -> mailbox index in White's coordinates."""
    return (10 - int(name[1])) * 10 + "abcdefgh".index(name[0]) + 1


def square_name(i, white):
    if not white:
        i = 119 - i
    return "abcdefgh"[i % 10 - 1] + str(10 - i // 10)


def move_to_uci(m, white):
    i, j, prom = m
    return square_name(i, white) + square_name(j, white) + prom.lower()


def uci_to_move(uci, white):
    i, j = square_index(uci[0:2]), square_index(uci[2:4])
    if not white:
        i, j = 119 - i, 119 - j
    return (i, j, uci[4:5].upper())


def drawish(board):
    """Material draws (called only when no pawns are left): lone minors, KNN v K."""
    if "Q" in board or "q" in board or "R" in board or "r" in board:
        return False
    ours = board.count("N") + board.count("B")
    theirs = board.count("n") + board.count("b")
    if ours <= 1 and theirs <= 1:
        return True
    if theirs == 0 and ours == 2 and board.count("N") == 2:
        return True
    if ours == 0 and theirs == 2 and board.count("n") == 2:
        return True
    return False


def has_pieces(board):
    return "Q" in board or "R" in board or "B" in board or "N" in board


# =============================================================================
# 4. Search
# =============================================================================
MATE = 100000
MATE_BOUND = MATE - 1000
INF = 10 ** 9
EXACT, LOWER, UPPER = 0, 1, 2
CONTEMPT = 20
MAX_PLY = 100
ORDER_VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 50, ".": 1,
               "P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}
QS_VALUE = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 950, ".": 100}


class TimeUp(Exception):
    pass


TT = {}
TT_LIMIT = 400000
REP = set()  # positions on the current game + search path (repetition = draw)
KILLERS = [[None, None] for _ in range(MAX_PLY + 2)]
HISTORY = {}  # (colour, from, to) index -> score of quiet moves that caused cutoffs
NODES = 0
DEADLINE = 0.0
DRAW = [0, 0]  # draw score indexed by "white to move", includes contempt
perf_counter = time.perf_counter


def draw_score(white):
    return DRAW[white]


def ordered_moves(pos, tt_move, ply, in_check):
    """Staged move ordering: TT move first, then captures (MVV-LVA),
    promotions, killer moves and quiet moves by history + PST gain."""
    if tt_move is not None:
        yield tt_move
    board, _score, cas, ep, white = pos
    moves = gen_moves(board, ep)
    if cas & 3 and not in_check:
        moves += castling_moves(board, cas, white)
    k1, k2 = KILLERS[ply]
    hist = HISTORY
    base = 14400 if white else 0
    mine = TABLES[white]
    scored = []
    for m in moves:
        if m == tt_move:
            continue
        i, j, prom = m
        q = board[j]
        p = board[i]
        if q != ".":
            key = 100000 + ORDER_VALUE[q] * 100 - ORDER_VALUE[p]
        elif prom:
            key = 90000 if prom == "Q" else -1000
        elif m == k1:
            key = 80000
        elif m == k2:
            key = 79000
        else:
            t = mine[p]
            key = hist.get(base + i * 120 + j, 0) + t[j] - t[i]
        scored.append((key, m))
    scored.sort(reverse=True)
    for _key, m in scored:
        yield m


def negamax(pos, depth, alpha, beta, ply, allow_null):
    global NODES
    NODES += 1
    if not NODES & 127 and perf_counter() > DEADLINE:
        raise TimeUp
    board, score, cas, ep, white = pos
    key = (board, white)
    if key in REP:
        return DRAW[white]
    if "P" not in board and "p" not in board and drawish(board):
        return DRAW[white]
    # Mate distance pruning: no line from here can beat a mate already found.
    if MATE - ply < beta:
        beta = MATE - ply
        if alpha >= beta:
            return beta
    ksq = board.index("K")
    in_check = attacked(board, ksq)
    if in_check:
        depth += 1  # check extension
    if depth <= 0 or ply >= MAX_PLY:
        # Quiescence search cannot see stalemate. When the side to move has only
        # king and pawns, check explicitly that it has a legal move.
        if not in_check and not has_pieces(board) and not any_legal(pos, ksq):
            return DRAW[white]
        return qsearch(pos, alpha, beta, ply, 0)

    tt_move = None
    entry = TT.get(pos)
    if entry is not None:
        e_depth, e_flag, e_val, tt_move = entry
        if e_depth >= depth:
            if e_val > MATE_BOUND:
                e_val -= ply
            elif e_val < -MATE_BOUND:
                e_val += ply
            if e_flag == EXACT or (e_flag == LOWER and e_val >= beta) or (e_flag == UPPER and e_val <= alpha):
                return e_val

    pv_node = beta - alpha > 1
    if not in_check and not pv_node:
        # Reverse futility: far above beta at shallow depth, assume a cutoff.
        if depth <= 3 and score - 110 * depth >= beta and beta > -MATE_BOUND:
            return score
        # Null move: let the opponent move twice; if we are still above beta,
        # the real position is almost surely a cutoff too.
        if allow_null and depth >= 3 and score >= beta and has_pieces(board):
            reduction = 3 if depth >= 6 else 2
            v = -negamax(null_move(pos), depth - 1 - reduction, -beta, -beta + 1, ply + 1, False)
            if v >= beta:
                return beta if v >= MATE_BOUND else v

    futile = not in_check and not pv_node and depth <= 2 and score + (150 if depth == 1 else 350) <= alpha
    orig_alpha = alpha
    best = -INF
    best_move = None
    legal = 0
    killers = KILLERS[ply]
    REP.add(key)
    for m in ordered_moves(pos, tt_move, ply, in_check):
        i, j, prom = m
        quiet = board[j] == "." and not prom and not (j == ep and board[i] == "P")
        if futile and quiet and legal:
            continue
        child = make(pos, m, ksq, in_check)
        if child is None:
            continue
        legal += 1
        if legal == 1:
            v = -negamax(child, depth - 1, -beta, -alpha, ply + 1, True)
        else:
            r = 0
            if depth >= 3 and quiet and not in_check and legal > 3 and m != killers[0] and m != killers[1]:
                r = 1 if legal < 10 or depth < 5 else 2
            v = -negamax(child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, True)
            if r and v > alpha:
                v = -negamax(child, depth - 1, -alpha - 1, -alpha, ply + 1, True)
            if alpha < v < beta:
                v = -negamax(child, depth - 1, -beta, -alpha, ply + 1, True)
        if v > best:
            best = v
            best_move = m
            if v > alpha:
                alpha = v
                if v >= beta:
                    if quiet:
                        if killers[0] != m:
                            killers[1] = killers[0]
                            killers[0] = m
                        idx = (14400 if white else 0) + i * 120 + j
                        HISTORY[idx] = min(HISTORY.get(idx, 0) + depth * depth, 50000)
                    break
    REP.discard(key)

    if legal == 0:
        return -MATE + ply if in_check else DRAW[white]

    stored = best
    if stored > MATE_BOUND:
        stored += ply
    elif stored < -MATE_BOUND:
        stored -= ply
    flag = UPPER if best <= orig_alpha else (LOWER if best >= beta else EXACT)
    if len(TT) < TT_LIMIT or pos in TT:
        TT[pos] = (depth, flag, stored, best_move)
    return best


def qsearch(pos, alpha, beta, ply, qply):
    """Quiescence search: only captures and promotions, until the position is quiet.
    When in check every evasion is searched so that mates are not missed."""
    global NODES
    NODES += 1
    if not NODES & 127 and perf_counter() > DEADLINE:
        raise TimeUp
    board, score, cas, ep, white = pos
    if "P" not in board and "p" not in board and drawish(board):
        return DRAW[white]
    ksq = board.index("K")
    in_check = attacked(board, ksq)
    if in_check and qply < 6:
        best = -MATE + ply
        moves = gen_moves(board, ep)
        moves.sort(key=lambda m: ORDER_VALUE[board[m[1]]], reverse=True)
        for m in moves:
            child = make(pos, m, ksq, True)
            if child is None:
                continue
            v = -qsearch(child, -beta, -alpha, ply + 1, qply + 1)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if v >= beta:
                        return v
        return best

    if score >= beta:
        return score
    best = score
    if score > alpha:
        alpha = score
    if qply >= 12:
        return score
    caps = gen_captures(board, ep)
    if not caps:
        return score
    caps.sort(key=lambda m: ORDER_VALUE[board[m[1]]] * 100 - ORDER_VALUE[board[m[0]]], reverse=True)
    for m in caps:
        i, j, prom = m
        # Delta pruning: even winning this piece cannot lift us to alpha.
        if not prom and score + QS_VALUE.get(board[j], 0) + 200 < alpha:
            continue
        child = make(pos, m, ksq, in_check)
        if child is None:
            continue
        v = -qsearch(child, -beta, -alpha, ply + 1, qply + 1)
        if v > best:
            best = v
            if v > alpha:
                alpha = v
                if v >= beta:
                    return v
    return best


def any_legal(pos, ksq):
    for m in gen_moves(pos[0], pos[3]):
        if make(pos, m, ksq, False) is not None:
            return True
    return False


def root_moves(pos):
    board, _score, cas, ep, white = pos
    ksq = board.index("K")
    in_check = attacked(board, ksq)
    moves = gen_moves(board, ep)
    if cas & 3 and not in_check:
        moves += castling_moves(board, cas, white)
    out = []
    for m in moves:
        child = make(pos, m, ksq, in_check)
        if child is not None:
            out.append((m, child))
    return out


def search(pos, soft_s, hard_s, game_keys, start=None, max_depth=64):
    """Iterative deepening. Returns (best_move, score, depth_reached).

    soft_s: do not start a new iteration after half of it is used.
    hard_s: abort the running iteration (TimeUp) at this point.
    Both are measured from `start` (the moment act() was called).
    """
    global DEADLINE, NODES, REP
    if start is None:
        start = perf_counter()
    DEADLINE = start + hard_s
    NODES = 0
    moves = root_moves(pos)
    if not moves:
        return None, 0, 0
    if len(moves) == 1:
        return moves[0][0], 0, 0
    board = pos[0]
    # Initial order: TT move, then captures by victim value.
    entry = TT.get(pos)
    tt_move = entry[3] if entry else None
    moves.sort(key=lambda mc: (mc[0] == tt_move, ORDER_VALUE[board[mc[0][1]]] if board[mc[0][1]] != "." else 0),
               reverse=True)
    for idx in list(HISTORY):
        value = HISTORY[idx] >> 3
        if value:
            HISTORY[idx] = value
        else:
            del HISTORY[idx]
    for k in KILLERS:
        k[0] = k[1] = None
    best_move, best_val, reached = moves[0][0], 0, 0
    for depth in range(1, max_depth + 1):
        REP = set(game_keys)
        alpha, beta = -INF, INF
        iter_best = None
        iter_val = -INF
        try:
            for idx, (m, child) in enumerate(moves):
                if idx == 0:
                    v = -negamax(child, depth - 1, -beta, -alpha, 1, True)
                else:
                    v = -negamax(child, depth - 1, -alpha - 1, -alpha, 1, True)
                    if v > alpha:
                        v = -negamax(child, depth - 1, -beta, -alpha, 1, True)
                if v > alpha:
                    alpha = v
                    iter_best, iter_val = (m, child), v
        except TimeUp:
            if iter_best is not None:
                best_move, best_val = iter_best[0], iter_val
            break
        best_move, best_val, reached = iter_best[0], iter_val, depth
        moves.remove(iter_best)
        moves.insert(0, iter_best)
        elapsed = perf_counter() - start
        if abs(best_val) > MATE_BOUND and depth >= 4:
            break
        if elapsed > soft_s * 0.5:
            break
    return best_move, best_val, reached


# =============================================================================
# 5. Opening book (small, hand-picked main lines)
# =============================================================================
BOOK_LINES = """
e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8
e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 e4d6 b5c6 d7c6 d4e5 d6f5
e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8
e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8e7 e1g1 e8g8 f1e1 d7d6
e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6 e4e5 d8e7
e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1b5 f8b4 e1g1 e8g8
e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5 f1d3
e2e4 e7e5 g1f3 d7d6 d2d4 e5d4 f3d4 g8f6 b1c3 f8e7
e2e4 e7e5 b1c3 g8f6 g1f3 b8c6 f1b5 f8b4
e2e4 e7e5 f1c4 g8f6 d2d3 c7c6 g1f3 d7d5
e2e4 e7e5 d2d4 e5d4 d1d4 b8c6 d4e3 g8f6 b1c3 f8b4
e2e4 e7e5 f2f4 d7d5 e4d5 e5e4 d2d3 g8f6
e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6
e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6
e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6 b1c3 d8c7
e2e4 c7c5 b1c3 b8c6 g1f3 g7g6 d2d4 c5d4 f3d4 f8g7
e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4 g1f3 b8c6
e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7 g5e7 d8e7
e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6 g1f3 d8b6
e2e4 e7e6 d2d4 d7d5 e4d5 e6d5 g1f3 g8f6 f1d3 f8d6
e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7
e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5
e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6 g1f3 c8f5
e2e4 d7d5 e4d5 g8f6 d2d4 f6d5 g1f3 g7g6
e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 g1f3 f8g7 f1e2 e8g8 e1g1
e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 c8g4 f1e2 e7e6
e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 g1f3 g8f6
e2e4 b8c6 d2d4 d7d5 b1c3 d5e4 d4d5 c6e5
e2e4 b7b6 d2d4 c8b7 f1d3 e7e6 g1f3
e2e4 a7a6 d2d4 e7e6 g1f3 d7d5
d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8 g1f3 b8d7
d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5 e2e3 e7e6 f1c4
d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5 e1g1 a7a6
d2d4 d7d5 g1f3 g8f6 c2c4 e7e6 b1c3 f8e7 c1f4 e8g8
d2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6
d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 d1c2 e8g8 a2a3 b4c3 c2c3
d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7 e1g1 e8g8
d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6
d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7
d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6
d2d4 g8f6 g1f3 d7d5 c2c4 e7e6 b1c3 f8e7
d2d4 g8f6 c1f4 d7d5 e2e3 e7e6 g1f3 c7c5
d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 f8e7 e1g1 e8g8 c2c4
d2d4 e7e6 c2c4 g8f6 b1c3 f8b4
d2d4 d7d6 e2e4 g8f6 b1c3 g7g6
d2d4 c7c5 d4d5 e7e5 e2e4 d7d6
c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6
c2c4 g8f6 b1c3 e7e5 g1f3 b8c6
c2c4 c7c5 g1f3 g8f6 b1c3 b8c6
c2c4 e7e6 b1c3 d7d5 d2d4 g8f6
g1f3 d7d5 d2d4 g8f6 c2c4 e7e6 b1c3 f8e7
g1f3 g8f6 d2d4 d7d5 c2c4 e7e6
g1f3 c7c5 e2e4 d7d6 d2d4
e2e3 e7e5 d2d4 e5d4 e3d4 d7d5
d2d3 e7e5 e2e4 g8f6 g1f3 b8c6
g2g3 d7d5 f1g2 g8f6 g1f3 c7c6
b2b3 e7e5 c1b2 b8c6 e2e3 g8f6
b2b4 e7e5 c1b2 f8b4 b2e5 g8f6
f2f4 d7d5 g1f3 g8f6 e2e3 g7g6
b1c3 d7d5 e2e4 d5d4 c3e2 e7e5
b1c3 d7d5 d2d4 g8f6 c1g5 b8d7
a2a3 e7e5 e2e4 g8f6
a2a4 e7e5 e2e4 g8f6
h2h3 e7e5 e2e4 g8f6
h2h4 d7d5 d2d4 g8f6
c2c3 e7e5 d2d4 e5d4 c3d4 d7d5
f2f3 e7e5 e2e4 g8f6
g2g4 d7d5 h2h3 e7e5
g1h3 d7d5 g2g3 e7e5
b1a3 e7e5 e2e4 g8f6
"""


def _build_book():
    book = {}
    for line in BOOK_LINES.strip().splitlines():
        moves = line.split()
        for k in range(len(moves)):
            prefix = " ".join(moves[:k])
            nxt = book.setdefault(prefix, {})
            nxt[moves[k]] = nxt.get(moves[k], 0) + 1
    return book


BOOK = _build_book()


def book_move(history, legal):
    options = BOOK.get(" ".join(history))
    if not options:
        return None
    choices = [m for m in options if m in legal]
    if not choices:
        return None
    weights = [options[m] for m in choices]
    return random.choices(choices, weights=weights)[0]


# =============================================================================
# 6. Game state across calls and time management
# =============================================================================
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
_GAME = {"history": [], "pos": None, "keys": []}


def game_keys(history, current):
    """Positions seen in this game, replayed from the start (for repetition draws).

    Cached between calls. If the replay does not reach the current position
    (e.g. the game started from a custom FEN), repetition history is dropped.
    """
    state = _GAME
    if state["pos"] is None or state["history"] != history[:len(state["history"])]:
        start = from_fen(START_FEN)
        state.update(history=[], pos=start, keys=[(start[0], start[4])])
    pos = state["pos"]
    for uci in history[len(state["history"]):]:
        pos = make(pos, uci_to_move(uci, pos[4]), 0, False)
        state["keys"].append((pos[0], pos[4]))
    state["pos"] = pos
    state["history"] = list(history)
    if (pos[0], pos[4]) != (current[0], current[4]):
        return {(current[0], current[4])}
    return set(state["keys"])


def material_info(board_white):
    """Phase and non-pawn material per colour from a White-oriented board."""
    phase = 0
    np_w = np_b = 0
    pawns_w = board_white.count("P")
    pawns_b = board_white.count("p")
    for p, value in (("N", 3), ("B", 3), ("R", 5), ("Q", 9)):
        cw, cb = board_white.count(p), board_white.count(p.lower())
        phase += PHASE_WEIGHT[p] * (cw + cb)
        np_w += value * cw
        np_b += value * cb
    return min(phase, 24), np_w, np_b, pawns_w, pawns_b


def choose_tables(fen):
    """Pick the PST set for this root position: phase blend plus mop-up mode."""
    global TABLES
    pos = from_fen(fen)
    board_white = pos[0] if pos[4] else pos[0][::-1].swapcase()
    phase, np_w, np_b, pawns_w, pawns_b = material_info(board_white)
    mopup = None
    if pawns_b == 0 and np_w >= 5 and np_w - np_b >= 4:
        mopup = (True, board_white.index("k"))
    elif pawns_w == 0 and np_b >= 5 and np_b - np_w >= 4:
        mopup = (False, board_white.index("K"))
    TABLES = build_tables(phase, mopup)
    return from_fen(fen)  # recompute the score with the chosen tables


# Clock bookkeeping across calls: the match runner charges us for more than our own
# computation (process wake-up, pipes, JSON). We measure that overhead by
# comparing how much the official clock dropped with how long act() took.
_CLOCK = {"prev_remaining": None, "prev_used": 0.0, "samples": []}


def _update_overhead(remaining):
    prev = _CLOCK["prev_remaining"]
    if prev is not None and remaining <= prev:
        observed = (prev - remaining) - _CLOCK["prev_used"]
        samples = _CLOCK["samples"]
        samples.append(min(max(observed, 0.0), 0.05))
        if len(samples) > 15:
            del samples[0]


def overhead_estimate():
    """Median of the recent per-move overheads (robust against load spikes)."""
    samples = sorted(_CLOCK["samples"])
    if not samples:
        return 0.002
    return samples[len(samples) // 2]


def time_budget(remaining, ply):
    """(soft, hard) seconds for this move, or None to play instantly.

    floor: never spent on searching. It pays for an instant move (plus the
    measured overhead) for every move we might still have to make,
    since the game is capped at 400 plies, plus a safety margin.
    The usable time above the floor is divided as if ~40 more moves had to be
    played: a geometric schedule that spends most in the opening/middlegame,
    shrinks smoothly and never runs dry.
    hard: the running search is aborted there no matter what.
    """
    moves_left = max(1, min((400 - ply) // 2, 150))
    floor = 0.15 + moves_left * (0.0015 + min(overhead_estimate(), 0.01))
    usable = remaining - floor
    if usable <= 0.002:
        return None
    soft = usable / 40.0
    hard = min(usable * 0.25, soft * 2.5)
    return soft, max(hard, 0.001)


def instant_move(pos):
    """No search: the move with the best one-ply static score (used in time trouble)."""
    best, best_score = None, None
    for m, child in root_moves(pos):
        score = -child[1]
        if best_score is None or score > best_score:
            best, best_score = m, score
    return best


def _fallback(observation):
    """Safety net: a one-ply material choice with python-chess."""
    legal = observation.get("legal_moves") or []
    try:
        board = chess.Board(observation["fen"])
        best, best_score = None, None
        for uci in legal:
            move = chess.Move.from_uci(uci)
            board.push(move)
            if board.is_checkmate():
                board.pop()
                return uci
            score = -_material_white(board) if board.turn == chess.WHITE else _material_white(board)
            board.pop()
            if best_score is None or score > best_score:
                best, best_score = uci, score
        if best is not None:
            return best
    except Exception:
        pass
    return random.choice(legal) if legal else "resign"


def _material_white(board):
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    return sum(values[p.piece_type] * (1 if p.color == chess.WHITE else -1) for p in board.piece_map().values())


def act(observation):
    """Called once per move. Returns {"move": uci}."""
    started = perf_counter()
    try:
        return {"move": _decide(observation, started)}
    except Exception:
        return {"move": _fallback(observation)}
    finally:
        try:
            _CLOCK["prev_remaining"] = float(observation.get("time_remaining_s"))
            _CLOCK["prev_used"] = perf_counter() - started
        except Exception:
            pass


def _decide(observation, started):
    legal = observation.get("legal_moves") or []
    if not legal:
        return "resign"
    if len(legal) == 1:
        return legal[0]
    legal_set = set(legal)
    history = observation.get("history") or []
    bm = book_move(history, legal_set)
    if bm is not None:
        return bm
    remaining = float(observation.get("time_remaining_s") or 1.0)
    _update_overhead(remaining)
    ply = int(observation.get("ply") or len(history))
    budget = time_budget(remaining, ply)
    pos = choose_tables(observation["fen"])
    keys = game_keys(history, pos)
    white = pos[4]
    DRAW[white] = -CONTEMPT
    DRAW[not white] = CONTEMPT
    if budget is None:
        move = instant_move(pos)
    else:
        if len(TT) > TT_LIMIT:
            TT.clear()
        soft, hard = budget
        move, _value, _depth = search(pos, soft, hard, keys, started)
    if move is not None:
        uci = move_to_uci(move, white)
        if uci in legal_set:
            return uci
    return _fallback(observation)


# =============================================================================
# 7. Textbook functions
# =============================================================================
EVAL_MATE = 100000.0


def _board_eval_white(board):
    """Evaluate a python-chess board from White's point of view."""
    if board.is_checkmate():
        return -EVAL_MATE if board.turn == chess.WHITE else EVAL_MATE
    if board.is_stalemate() or board.is_insufficient_material() or board.is_seventyfive_moves() \
            or board.is_fivefold_repetition():
        return 0.0
    fen = board.fen()
    pos = from_fen(fen)
    board_white = pos[0] if pos[4] else pos[0][::-1].swapcase()
    phase = material_info(board_white)[0]
    tables = build_tables(phase)
    white_t, black_t = tables[1], tables[0]
    score = 0
    for i, p in enumerate(board_white):
        if p.isupper():
            score += white_t[p][i]
        elif p.islower():
            score -= black_t[p.upper()][119 - i]
    return float(score)


def evaluate(fen):
    """Heuristic score from White's point of view (centipawns).

    Features: material (PeSTO piece values) and piece-square tables, both
    blended between middlegame and endgame by the game phase. Checkmate is
    +/-100000, any drawn ending is 0.
    """
    return _board_eval_white(chess.Board(fen))


def minimax(fen, depth):
    """Plain minimax to a fixed depth. Returns {"value", "nodes"}."""
    board = chess.Board(fen)
    count = [0]

    def mm(d):
        count[0] += 1
        if d == 0 or board.is_game_over():
            return _board_eval_white(board)
        maximizing = board.turn == chess.WHITE
        best = -float("inf") if maximizing else float("inf")
        for move in list(board.legal_moves):
            board.push(move)
            v = mm(d - 1)
            board.pop()
            best = max(best, v) if maximizing else min(best, v)
        return best

    value = mm(depth)
    return {"value": value, "nodes": count[0]}


def alphabeta(fen, depth):
    """Minimax with alpha-beta pruning (captures searched first so that
    cutoffs come early). Returns {"value", "nodes"}; value equals minimax."""
    board = chess.Board(fen)
    count = [0]

    def ordered(b):
        moves = list(b.legal_moves)
        moves.sort(key=lambda m: (b.is_capture(m), m.promotion is not None), reverse=True)
        return moves

    def ab(d, alpha, beta):
        count[0] += 1
        if d == 0 or board.is_game_over():
            return _board_eval_white(board)
        if board.turn == chess.WHITE:
            value = -float("inf")
            for move in ordered(board):
                board.push(move)
                value = max(value, ab(d - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = float("inf")
        for move in ordered(board):
            board.push(move)
            value = min(value, ab(d - 1, alpha, beta))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    value = ab(depth, -float("inf"), float("inf"))
    return {"value": value, "nodes": count[0]}
