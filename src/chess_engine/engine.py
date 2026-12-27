"""Chess engine (v16).

Overview
--------
* ``act`` runs our own search engine:
  iterative deepening, negamax alpha-beta (principal variation search) with a
  transposition table, quiescence search, null-move pruning, late-move
  reductions, check extensions, killer / history move ordering and a tapered
  hand-written evaluation (material, piece-square tables, pawn structure,
  passed pawns, king shelter, bishop pair, endgame mop-up and draw scaling).
* The board is a 120-character string (10x12 mailbox) that is always seen
  from the side to move (the board is rotated after every move), so one move
  generator and one set of tables serve both colours.
* python-chess is used only for the reference functions
  (``evaluate``/``minimax``/``alphabeta`` on FEN strings) and never decides a move.
* Time: the whole game has 5 s per player. A geometric schedule spends a fixed
  fraction of the remaining clock per move and keeps a safety reserve, and the
  search is aborted hard if it overruns.
"""
import gc
import re
import time

import chess

gc.disable()  # the engine creates no reference cycles; this avoids collector pauses

# =====================================================================================
# Board representation
# =====================================================================================
# Index = 21 + 10 * row + col, row 0 = rank 8 (seen from the side to move), col 0 = a.
A1, H1, A8, H8 = 91, 98, 21, 28
N, E, S, W = -10, 1, 10, -1

MATE = 100000
MATE_LOWER = MATE - 2000
INF = 10 ** 9

DIRS = {
    "P": (N, N + N, N + W, N + E),
    "N": (N + N + E, E + N + E, E + S + E, S + S + E, S + S + W, W + S + W, W + N + W, N + N + W),
    "B": (N + E, S + E, S + W, N + W),
    "R": (N, E, S, W),
    "Q": (N, E, S, W, N + E, S + E, S + W, N + W),
    "K": (N, E, S, W, N + E, S + E, S + W, N + W),
}
KNIGHT_D = DIRS["N"]
KING_D = DIRS["K"]
ORTHO = DIRS["R"]
DIAG = DIRS["B"]
SLIDERS = {"B": True, "R": True, "Q": True}

# ------------------------------------------------------------------ evaluation tables
# Material, middle game / end game (centipawns).
MAT_MG = {"P": 85, "N": 330, "B": 345, "R": 470, "Q": 1000, "K": 0}
MAT_EG = {"P": 110, "N": 300, "B": 320, "R": 525, "Q": 960, "K": 0}
PHASE = {"P": 0, "N": 1, "B": 1, "R": 2, "Q": 4, "K": 0}
MVV = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 950, "k": 20000, ".": 0}
LVA = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 2}
SEEV = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 950, "K": 20000,
        "p": 100, "n": 320, "b": 330, "r": 500, "q": 950, "k": 20000, ".": 0}

# Piece-square tables written from White's view, rank 8 first. All of them are
# symmetric between the a- and h-side, because the board is rotated by 180 degrees.
PST_MG = {
    "P": (
        0, 0, 0, 0, 0, 0, 0, 0,
        60, 60, 60, 60, 60, 60, 60, 60,
        20, 25, 30, 40, 40, 30, 25, 20,
        5, 10, 15, 30, 30, 15, 10, 5,
        0, 3, 10, 24, 24, 10, 3, 0,
        2, 0, 4, 8, 8, 4, 0, 2,
        0, 0, 0, -12, -12, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0),
    "N": (
        -60, -35, -25, -20, -20, -25, -35, -60,
        -30, -10, 0, 5, 5, 0, -10, -30,
        -20, 5, 15, 20, 20, 15, 5, -20,
        -20, 10, 20, 25, 25, 20, 10, -20,
        -20, 5, 15, 25, 25, 15, 5, -20,
        -25, 0, 12, 15, 15, 12, 0, -25,
        -30, -15, 0, 5, 5, 0, -15, -30,
        -50, -30, -20, -20, -20, -20, -30, -50),
    "B": (
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 15, 15, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 8, 0, 0, 0, 0, 8, -10,
        -20, -10, -15, -10, -10, -15, -10, -20),
    "R": (
        5, 10, 10, 10, 10, 10, 10, 5,
        15, 20, 20, 20, 20, 20, 20, 15,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -10, -5, 0, 0, 0, 0, -5, -10,
        -6, -4, 4, 8, 8, 4, -4, -6),
    "Q": (
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        -5, 0, 5, 5, 5, 5, 0, -5,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -10, 0, 2, 2, 2, 2, 0, -10,
        -20, -10, -10, 0, 0, -10, -10, -20),
    "K": (
        -60, -60, -60, -60, -60, -60, -60, -60,
        -50, -50, -50, -50, -50, -50, -50, -50,
        -40, -40, -40, -45, -45, -40, -40, -40,
        -30, -35, -35, -40, -40, -35, -35, -30,
        -20, -25, -25, -30, -30, -25, -25, -20,
        -10, -15, -15, -20, -20, -15, -15, -10,
        10, 10, -5, -15, -15, -5, 10, 10,
        20, 30, 10, 0, 0, 10, 30, 20),
}
PST_EG = {
    "P": (
        0, 0, 0, 0, 0, 0, 0, 0,
        90, 90, 90, 90, 90, 90, 90, 90,
        55, 55, 55, 55, 55, 55, 55, 55,
        30, 30, 30, 30, 30, 30, 30, 30,
        15, 15, 15, 15, 15, 15, 15, 15,
        5, 5, 5, 5, 5, 5, 5, 5,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0),
    "N": (
        -40, -25, -20, -15, -15, -20, -25, -40,
        -25, -10, 0, 5, 5, 0, -10, -25,
        -20, 0, 10, 15, 15, 10, 0, -20,
        -15, 5, 15, 20, 20, 15, 5, -15,
        -15, 5, 15, 20, 20, 15, 5, -15,
        -20, 0, 10, 15, 15, 10, 0, -20,
        -25, -10, 0, 5, 5, 0, -10, -25,
        -40, -25, -20, -15, -15, -20, -25, -40),
    "B": (
        -15, -10, -8, -5, -5, -8, -10, -15,
        -10, -5, 0, 0, 0, 0, -5, -10,
        -8, 0, 5, 5, 5, 5, 0, -8,
        -5, 0, 5, 10, 10, 5, 0, -5,
        -5, 0, 5, 10, 10, 5, 0, -5,
        -8, 0, 5, 5, 5, 5, 0, -8,
        -10, -5, 0, 0, 0, 0, -5, -10,
        -15, -10, -8, -5, -5, -8, -10, -15),
    "R": (
        5, 5, 5, 5, 5, 5, 5, 5,
        12, 12, 12, 12, 12, 12, 12, 12,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0),
    "Q": (
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -10, 5, 10, 10, 10, 10, 5, -10,
        -5, 5, 10, 15, 15, 10, 5, -5,
        -5, 5, 10, 15, 15, 10, 5, -5,
        -10, 5, 10, 10, 10, 10, 5, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20),
    "K": (
        -50, -30, -20, -20, -20, -20, -30, -50,
        -30, -10, 0, 5, 5, 0, -10, -30,
        -20, 0, 15, 20, 20, 15, 0, -20,
        -20, 5, 20, 30, 30, 20, 5, -20,
        -20, 5, 20, 30, 30, 20, 5, -20,
        -20, 0, 15, 20, 20, 15, 0, -20,
        -30, -15, 0, 0, 0, 0, -15, -30,
        -50, -35, -25, -20, -20, -25, -35, -50),
}


def _pad(piece, table, material):
    out = [0] * 120
    for k, value in enumerate(table):
        row, col = divmod(k, 8)
        out[21 + 10 * row + col] = value + material[piece]
    return out


# MG[p][sq] for own pieces (upper case); MGC[q][sq] = value of enemy piece q (lower
# case) standing on sq, as seen from the enemy, i.e. table index 119 - sq.
MG = {p: _pad(p, PST_MG[p], MAT_MG) for p in PST_MG}
EG = {p: _pad(p, PST_EG[p], MAT_EG) for p in PST_EG}
MGC = {p.lower(): MG[p][::-1] for p in MG}
EGC = {p.lower(): EG[p][::-1] for p in EG}

# Board squares and helpers for files / ranks.
SQUARES = [21 + 10 * r + c for r in range(8) for c in range(8)]
FILE_OF = [(i % 10) - 1 for i in range(120)]
RANK_OF = [9 - (i // 10) for i in range(120)]  # 0 = own back rank ... 7 = enemy back rank
CENTER_DIST = [0] * 120
for _sq in SQUARES:
    _f, _r = FILE_OF[_sq], RANK_OF[_sq]
    CENTER_DIST[_sq] = max(3 - _f, _f - 4) + max(3 - _r, _r - 4)


def sq_dist(a, b):
    return max(abs(FILE_OF[a] - FILE_OF[b]), abs(RANK_OF[a] - RANK_OF[b]))


UPPER_RE = re.compile("[PNBRQK]")

# Squares on a common rank, file or diagonal: only such pieces can be pinned to the king.
ALIGNED = [[False] * 120 for _ in range(120)]
for _a in SQUARES:
    for _b in SQUARES:
        _df = FILE_OF[_a] - FILE_OF[_b]
        _dr = RANK_OF[_a] - RANK_OF[_b]
        ALIGNED[_a][_b] = _df == 0 or _dr == 0 or _df == _dr or _df == -_dr

LOWER = "pnbrqk"
PHASE_L = {"p": 0, "n": 1, "b": 1, "r": 2, "q": 4, "k": 0}

# =====================================================================================
# Position: (board, mg, eg, phase, my_castle, their_castle, ep)
#   castle rights = (rook on a1 side, rook on h1 side) in that side's own orientation
# =====================================================================================


def attacked(board, sq):
    """Is square sq attacked by the enemy (lower-case) pieces?"""
    if board[sq - 9] == "p" or board[sq - 11] == "p":
        return True
    for d in KNIGHT_D:
        if board[sq + d] == "n":
            return True
    for d in KING_D:
        if board[sq + d] == "k":
            return True
    for d in ORTHO:
        j = sq + d
        q = board[j]
        while q == ".":
            j += d
            q = board[j]
        if q == "r" or q == "q":
            return True
    for d in DIAG:
        j = sq + d
        q = board[j]
        while q == ".":
            j += d
            q = board[j]
        if q == "b" or q == "q":
            return True
    return False


def attacked_by_upper(board, sq):
    """Is square sq attacked by the upper-case pieces (pawns moving north)?"""
    if board[sq + 9] == "P" or board[sq + 11] == "P":
        return True
    for d in KNIGHT_D:
        if board[sq + d] == "N":
            return True
    for d in KING_D:
        if board[sq + d] == "K":
            return True
    for d in ORTHO:
        j = sq + d
        q = board[j]
        while q == ".":
            j += d
            q = board[j]
        if q == "R" or q == "Q":
            return True
    for d in DIAG:
        j = sq + d
        q = board[j]
        while q == ".":
            j += d
            q = board[j]
        if q == "B" or q == "Q":
            return True
    return False


def gen_moves(pos):
    """All pseudo-legal moves (from, to, promotion) for the side to move."""
    board = pos[0]
    wc = pos[4]
    ep = pos[6]
    moves = []
    append = moves.append
    for match in UPPER_RE.finditer(board):
        i = match.start()
        p = board[i]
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
                if board[j] in LOWER or (j == ep and ep):
                    if j < 30:
                        append((i, j, "Q"))
                        append((i, j, "N"))
                        append((i, j, "R"))
                        append((i, j, "B"))
                    else:
                        append((i, j, ""))
        elif p == "N":
            for d in KNIGHT_D:
                q = board[i + d]
                if q == "." or q in LOWER:
                    append((i, i + d, ""))
        elif p == "K":
            for d in KING_D:
                q = board[i + d]
                if q == "." or q in LOWER:
                    append((i, i + d, ""))
            if wc[0] or wc[1]:
                for rook, d, right in ((A1, W, wc[0]), (H1, E, wc[1])):
                    if not right or board[rook] != "R":
                        continue
                    k = i + d
                    while k != rook and board[k] == ".":
                        k += d
                    if k == rook and not attacked(board, i) and not attacked(board, i + d) and not attacked(board, i + 2 * d):
                        append((i, i + 2 * d, ""))
        else:
            for d in DIRS[p]:
                j = i + d
                q = board[j]
                while q == ".":
                    append((i, j, ""))
                    j += d
                    q = board[j]
                if q in LOWER:
                    append((i, j, ""))
    return moves


def gen_captures(pos):
    """Captures and queen promotions only (for quiescence search)."""
    board = pos[0]
    ep = pos[6]
    moves = []
    append = moves.append
    for match in UPPER_RE.finditer(board):
        i = match.start()
        p = board[i]
        if p == "P":
            if i < 40 and board[i - 10] == ".":
                append((i, i - 10, "Q"))
            for j in (i - 11, i - 9):
                if board[j] in LOWER or (j == ep and ep):
                    append((i, j, "Q" if j < 30 else ""))
        elif p == "N":
            for d in KNIGHT_D:
                if board[i + d] in LOWER:
                    append((i, i + d, ""))
        elif p == "K":
            for d in KING_D:
                if board[i + d] in LOWER:
                    append((i, i + d, ""))
        else:
            for d in DIRS[p]:
                j = i + d
                q = board[j]
                while q == ".":
                    j += d
                    q = board[j]
                if q in LOWER:
                    append((i, j, ""))
    return moves


def make_move(pos, move):
    """Play move and return the new position, rotated to the opponent's view."""
    board, mg, eg, ph, wc, bc, ep = pos
    i, j, prom = move
    p = board[i]
    q = board[j]
    t = MG[p]
    mg += t[j] - t[i]
    t = EG[p]
    eg += t[j] - t[i]
    if q != ".":
        mg += MGC[q][j]
        eg += EGC[q][j]
        ph -= PHASE_L[q]
        if j == A8:
            bc = (bc[0], False)
        elif j == H8:
            bc = (False, bc[1])
    new_ep = 0
    if p == "P":
        if prom or (j == ep and q == ".") or j - i == -20:
            b = list(board)
            b[i] = "."
            b[j] = p
            if prom:
                b[j] = prom
                mg += MG[prom][j] - MG["P"][j]
                eg += EG[prom][j] - EG["P"][j]
                ph += PHASE[prom]
            elif j - i == -20:
                if board[j + 1] == "p" or board[j - 1] == "p":
                    new_ep = 119 - (i - 10)
            else:  # en passant
                b[j + 10] = "."
                mg += MGC["p"][j + 10]
                eg += EGC["p"][j + 10]
            nb = "".join(b)
            return (nb[::-1].swapcase(), -mg, -eg, ph, bc, wc, new_ep)
    elif p == "K":
        wc = (False, False)
        if j - i == 2 or i - j == 2:
            b = list(board)
            b[i] = "."
            b[j] = p
            rook = A1 if j < i else H1
            mid = (i + j) // 2
            b[rook] = "."
            b[mid] = "R"
            mg += MG["R"][mid] - MG["R"][rook]
            eg += EG["R"][mid] - EG["R"][rook]
            nb = "".join(b)
            return (nb[::-1].swapcase(), -mg, -eg, ph, bc, wc, 0)
    elif p == "R":
        if i == A1:
            wc = (False, wc[1])
        elif i == H1:
            wc = (wc[0], False)
    if i < j:
        nb = board[:i] + "." + board[i + 1:j] + p + board[j + 1:]
    else:
        nb = board[:j] + p + board[j + 1:i] + "." + board[i + 1:]
    return (nb[::-1].swapcase(), -mg, -eg, ph, bc, wc, new_ep)


def make_null(pos):
    board, mg, eg, ph, wc, bc, ep = pos
    return (board[::-1].swapcase(), -mg, -eg, ph, bc, wc, 0)


def has_legal_move(pos):
    board = pos[0]
    ksq = board.find("K")
    for m in gen_moves(pos):
        child = make_move(pos, m)
        if not attacked_by_upper(child[0], 119 - (m[1] if m[0] == ksq else ksq)):
            return True
    return False


# =====================================================================================
# FEN / UCI conversion
# =====================================================================================


def pos_from_fen(fen):
    parts = fen.split()
    placement, turn, castling, ep_sq = parts[0], parts[1], parts[2], parts[3]
    rows = []
    for row in placement.split("/"):
        line = ""
        for ch in row:
            line += "." * int(ch) if ch.isdigit() else ch
        rows.append(" " + line + "\n")
    board = " " * 9 + "\n" + " " * 9 + "\n" + "".join(rows) + " " * 9 + "\n" + " " * 9 + "\n"
    wc = ("Q" in castling and board[A1] == "R" and board[95] == "K",
          "K" in castling and board[H1] == "R" and board[95] == "K")
    bc = ("k" in castling and board[H8] == "r" and board[25] == "k",
          "q" in castling and board[A8] == "r" and board[25] == "k")  # black: rook h8 -> rotated a1
    ep = 0
    if ep_sq != "-":
        ep = 21 + 10 * (8 - int(ep_sq[1])) + (ord(ep_sq[0]) - ord("a"))
    mg = eg = ph = 0
    for i, p in enumerate(board):
        if p in "PNBRQK":
            mg += MG[p][i]
            eg += EG[p][i]
            ph += PHASE[p]
        elif p in LOWER:
            mg -= MGC[p][i]
            eg -= EGC[p][i]
            ph += PHASE_L[p]
    pos = (board, mg, eg, ph, wc, bc, ep)
    if turn == "b":
        pos = (board[::-1].swapcase(), -mg, -eg, ph, bc, wc, (119 - ep) if ep else 0)
    return pos


def sq_name(i, white):
    if not white:
        i = 119 - i
    return "abcdefgh"[(i % 10) - 1] + str(10 - i // 10)


def name_sq(s, white):
    i = 21 + 10 * (8 - int(s[1])) + (ord(s[0]) - ord("a"))
    return i if white else 119 - i


def move_to_uci(move, white):
    i, j, prom = move
    return sq_name(i, white) + sq_name(j, white) + prom.lower()


def uci_to_move(uci, white):
    return (name_sq(uci[0:2], white), name_sq(uci[2:4], white), uci[4:].upper())


# =====================================================================================
# Evaluation (side to move's point of view, centipawns)
# =====================================================================================
PASSED_MG = (0, 5, 10, 15, 25, 45, 70, 0)
PASSED_EG = (0, 10, 18, 30, 55, 90, 140, 0)
ISOLATED_MG, ISOLATED_EG = 10, 14
DOUBLED_MG, DOUBLED_EG = 8, 18
SHIELD_MG = 12
KING_OPEN_FILE_MG = 15
ROOK_OPEN_MG, ROOK_OPEN_EG = 22, 10
ROOK_SEMI_MG, ROOK_SEMI_EG = 10, 6
TEMPO = 10
BISHOP_PAIR_MG, BISHOP_PAIR_EG = 25, 45

PAWN_TRANS = str.maketrans("NBRQKnbrqk", "..........")
_pawn_cache = {}
_king_cache = {}


def _pawn_entry(key):
    """Pawn structure for both sides, computed once per pawn layout.

    Returns (mg, eg, my_passers, their_passers, my_files, their_files) where the
    passers are lists of (square, rank seen from the owner) and files count pawns.
    """
    mine = [i for i in SQUARES if key[i] == "P"]
    theirs = [i for i in SQUARES if key[i] == "p"]
    mf = [0] * 10
    tf = [0] * 10
    for i in mine:
        mf[FILE_OF[i] + 1] += 1
    for i in theirs:
        tf[FILE_OF[i] + 1] += 1
    mg = eg = 0
    for f in range(1, 9):
        if mf[f] > 1:
            mg -= DOUBLED_MG * (mf[f] - 1)
            eg -= DOUBLED_EG * (mf[f] - 1)
        if tf[f] > 1:
            mg += DOUBLED_MG * (tf[f] - 1)
            eg += DOUBLED_EG * (tf[f] - 1)
    my_pass = []
    their_pass = []
    for i in mine:
        f = FILE_OF[i] + 1
        if mf[f - 1] == 0 and mf[f + 1] == 0:
            mg -= ISOLATED_MG
            eg -= ISOLATED_EG
        passed = True
        for e in theirs:
            if e < i - 8 and -1 <= FILE_OF[e] + 1 - f <= 1:
                passed = False
                break
        if passed:
            r = RANK_OF[i]
            mg += PASSED_MG[r]
            eg += PASSED_EG[r]
            my_pass.append((i, r))
    for i in theirs:
        f = FILE_OF[i] + 1
        if tf[f - 1] == 0 and tf[f + 1] == 0:
            mg += ISOLATED_MG
            eg += ISOLATED_EG
        passed = True
        for e in mine:
            if e > i + 8 and -1 <= FILE_OF[e] + 1 - f <= 1:
                passed = False
                break
        if passed:
            r = 7 - RANK_OF[i]
            mg -= PASSED_MG[r]
            eg -= PASSED_EG[r]
            their_pass.append((i, r))
    return (mg, eg, my_pass, their_pass, mf, tf)


def _king_terms(key, entry, k, ek):
    """King shelter (middle game) and king proximity to passed pawns (end game)."""
    mg = eg = 0
    my_pass, their_pass, mf, tf = entry[2], entry[3], entry[4], entry[5]
    # shelter for our king (we move north = -10)
    if k > 0 and RANK_OF[k] <= 1:
        shield = 0
        for d in (-11, -10, -9):
            if key[k + d] == "P":
                shield += 2
            elif key[k + d - 10] == "P":
                shield += 1
        mg += SHIELD_MG * (shield - 4) // 2
        f = FILE_OF[k] + 1
        for ff in (f - 1, f, f + 1):
            if 1 <= ff <= 8 and mf[ff] == 0:
                mg -= KING_OPEN_FILE_MG
    if ek > 0 and RANK_OF[ek] >= 6:
        shield = 0
        for d in (11, 10, 9):
            if key[ek + d] == "p":
                shield += 2
            elif key[ek + d + 10] == "p":
                shield += 1
        mg -= SHIELD_MG * (shield - 4) // 2
        f = FILE_OF[ek] + 1
        for ff in (f - 1, f, f + 1):
            if 1 <= ff <= 8 and tf[ff] == 0:
                mg += KING_OPEN_FILE_MG
    # passed pawns: own king near the stop square is good, enemy king far is good
    for i, r in my_pass:
        front = i - 10
        if k > 0:
            eg -= 2 * r * sq_dist(k, front)
        if ek > 0:
            eg += 3 * r * sq_dist(ek, front)
    for i, r in their_pass:
        front = i + 10
        if ek > 0:
            eg += 2 * r * sq_dist(ek, front)
        if k > 0:
            eg -= 3 * r * sq_dist(k, front)
    return mg, eg


def evaluate_pos(pos):
    """Static evaluation from the side to move's point of view (centipawns)."""
    board, mg, eg, ph = pos[0], pos[1], pos[2], pos[3]
    key = board.translate(PAWN_TRANS)
    entry = _pawn_cache.get(key)
    if entry is None:
        if len(_pawn_cache) > 200000:
            _pawn_cache.clear()
        entry = _pawn_entry(key)
        _pawn_cache[key] = entry
    k = board.find("K")
    ek = board.find("k")
    kkey = (key, k, ek)
    kt = _king_cache.get(kkey)
    if kt is None:
        if len(_king_cache) > 200000:
            _king_cache.clear()
        kt = _king_terms(key, entry, k, ek)
        _king_cache[kkey] = kt
    mg += entry[0] + kt[0]
    eg += entry[1] + kt[1]
    if board.count("B") >= 2:
        mg += BISHOP_PAIR_MG
        eg += BISHOP_PAIR_EG
    if board.count("b") >= 2:
        mg -= BISHOP_PAIR_MG
        eg -= BISHOP_PAIR_EG
    # rooks on open / half-open files
    mf, tf = entry[4], entry[5]
    for r in (board.find("R"), board.rfind("R")):
        if r > 0:
            f = FILE_OF[r] + 1
            if mf[f] == 0:
                if tf[f] == 0:
                    mg += ROOK_OPEN_MG
                    eg += ROOK_OPEN_EG
                else:
                    mg += ROOK_SEMI_MG
                    eg += ROOK_SEMI_EG
    for r in (board.find("r"), board.rfind("r")):
        if r > 0:
            f = FILE_OF[r] + 1
            if tf[f] == 0:
                if mf[f] == 0:
                    mg -= ROOK_OPEN_MG
                    eg -= ROOK_OPEN_EG
                else:
                    mg -= ROOK_SEMI_MG
                    eg -= ROOK_SEMI_EG
    p = ph if ph < 24 else 24
    score = (mg * p + eg * (24 - p)) // 24
    if ph <= 10:
        score = endgame_adjust(board, score)
    return score + TEMPO


def endgame_adjust(board, score):
    """Draw scaling for material that cannot win and mop-up for won endings."""
    P, p = board.count("P"), board.count("p")
    myn = board.count("N") * 3 + board.count("B") * 3 + board.count("R") * 5 + board.count("Q") * 9
    opn = board.count("n") * 3 + board.count("b") * 3 + board.count("r") * 5 + board.count("q") * 9
    if score > 0:
        strong_pawns, strong_npm, weak_npm, weak_pawns = P, myn, opn, p
    else:
        strong_pawns, strong_npm, weak_npm, weak_pawns = p, opn, myn, P
    if strong_pawns == 0:
        if strong_npm <= 3:
            return score // 16  # a lone minor piece cannot mate
        if strong_npm == 6 and weak_npm == 0 and board.count("N" if score > 0 else "n") == 2:
            return score // 16  # two knights cannot force mate
        if strong_npm - weak_npm <= 3:
            score = score // 4  # e.g. rook vs minor, minor+rook vs rook
    if weak_pawns == 0 and strong_npm >= 5 and strong_npm - weak_npm >= 5 and abs(score) > 200:
        # mop-up: drive the weak king to the edge and bring our king closer
        k1 = board.find("K")
        k2 = board.find("k")
        if k1 > 0 and k2 > 0:
            dist = abs(FILE_OF[k1] - FILE_OF[k2]) + abs(RANK_OF[k1] - RANK_OF[k2])
            if score > 0:
                score += 200 + 12 * CENTER_DIST[k2] + 6 * (14 - dist)
            else:
                score -= 200 + 12 * CENTER_DIST[k1] + 6 * (14 - dist)
    return score


def insufficient(board):
    """True if neither side can mate (K v K, K+minor v K)."""
    if "P" in board or "p" in board or "R" in board or "r" in board or "Q" in board or "q" in board:
        return False
    return board.count("N") + board.count("B") + board.count("n") + board.count("b") <= 1


# =====================================================================================
# Search
# =====================================================================================


class TimeUp(Exception):
    pass


TT = {}
TT_MAX = 700000
EXACT, LOWER_B, UPPER_B = 0, 1, 2
CONTEMPT = 20
CHECK_EVERY = 63  # look at the clock every 64 nodes
LAZY_MARGIN = 260
LMP_COUNT = (0, 6, 11, 18)


class Search:
    def __init__(self, history_keys, root_hm, contempt=CONTEMPT):
        self.contempt = contempt  # a draw counts as -contempt for the side to move at the root
        self.nodes = 0
        self.deadline = INF
        self.history_keys = history_keys  # positions that already occurred in the game
        self.path_set = set()
        self.killers = [[None, None] for _ in range(160)]
        self.hist = {}
        self.root_hm = root_hm

    # ------------------------------------------------------------- quiescence
    def qsearch(self, pos, alpha, beta, ply, first):
        self.nodes += 1
        if not self.nodes & CHECK_EVERY and time.perf_counter() > self.deadline:
            raise TimeUp
        board = pos[0]
        if first and not ("Q" in board or "R" in board or "B" in board or "N" in board):
            # only king and pawns: stalemate is a real danger at the horizon
            if not has_legal_move(pos):
                if attacked(board, board.find("K")):
                    return -(MATE - ply)
                return -self.contempt if ply % 2 == 0 else self.contempt
        ph = pos[3]
        if ph > 10:
            # lazy evaluation: material + tables alone are already far above beta
            p = ph if ph < 24 else 24
            stand = (pos[1] * p + pos[2] * (24 - p)) // 24 + TEMPO
            if stand - LAZY_MARGIN >= beta:
                return stand - LAZY_MARGIN
        stand = evaluate_pos(pos)
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        best = stand
        caps = gen_captures(pos)
        if not caps:
            return best
        scored = []
        for m in caps:
            q = board[m[1]]
            if q == "k":
                return MATE - ply
            scored.append((MVV[q] * 10 - LVA[board[m[0]]] + (9000 if m[2] else 0), m))
        scored.sort(reverse=True)
        for sc, m in scored:
            i, j, prom = m
            q = board[j]
            gain = SEEV[q] + (850 if prom else 0)
            if stand + gain + 200 < alpha:
                continue  # delta pruning: even winning this piece cannot reach alpha
            if SEEV[board[i]] > SEEV[q] + 50 and not prom and attacked(board, j):
                continue  # losing capture: our piece is worth more and the square is defended
            score = -self.qsearch(make_move(pos, m), -beta, -alpha, ply + 1, False)
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        return score
        return best

    # ------------------------------------------------------------- move ordering
    def _ordered(self, pos, board, tt_move, k0, k1):
        """Moves in search order: the TT move first (before any generation), then
        captures by MVV-LVA, queen promotions, killer moves and history scores."""
        if tt_move is not None:
            yield 10000000, tt_move
        hist = self.hist
        ordered = []
        for m in gen_moves(pos):
            q = board[m[1]]
            if q != ".":
                s = 1000000 + MVV[q] * 10 - LVA[board[m[0]]]
            elif m[2]:
                s = 900000 if m[2] == "Q" else -1000
            elif m == k0:
                s = 800000
            elif m == k1:
                s = 790000
            else:
                s = hist.get(m, 0)
            ordered.append((s, m))
        ordered.sort(reverse=True)
        for item in ordered:
            if item[1] != tt_move:
                yield item

    # ------------------------------------------------------------- main search
    def search(self, pos, depth, alpha, beta, ply, hm, can_null):
        board = pos[0]
        if pos in self.path_set or pos in self.history_keys or hm >= 100 or insufficient(board):
            return -self.contempt if ply % 2 == 0 else self.contempt
        if MATE - ply <= alpha:
            return alpha  # mate distance pruning
        ksq = board.find("K")
        in_check = attacked(board, ksq)
        if in_check:
            depth += 1
        if depth <= 0:
            return self.qsearch(pos, alpha, beta, ply, True)
        self.nodes += 1
        if not self.nodes & CHECK_EVERY and time.perf_counter() > self.deadline:
            raise TimeUp

        pv_node = beta - alpha > 1
        entry = TT.get(pos)
        tt_move = None
        if entry is not None:
            d, flag, sc, tt_move = entry
            if d >= depth and not pv_node:
                if sc > MATE_LOWER:
                    sc -= ply
                elif sc < -MATE_LOWER:
                    sc += ply
                if flag == EXACT or (flag == LOWER_B and sc >= beta) or (flag == UPPER_B and sc <= alpha):
                    return sc

        static = None
        if not in_check and not pv_node:
            static = evaluate_pos(pos)
            # reverse futility pruning: far above beta near the leaves
            if depth <= 3 and static - 110 * depth >= beta and beta > -MATE_LOWER and beta < MATE_LOWER:
                return static - 110 * depth
            # null move pruning (not with only king and pawns: zugzwang)
            if can_null and depth >= 2 and static >= beta and ("Q" in board or "R" in board or "B" in board or "N" in board):
                r = 3 if depth >= 6 else 2
                self.path_set.add(pos)
                try:
                    score = -self.search(make_null(pos), depth - 1 - r, -beta, -beta + 1, ply + 1, hm + 1, False)
                finally:
                    self.path_set.discard(pos)
                if score >= beta:
                    return beta if score >= MATE_LOWER else score

        # ---- move ordering: TT move, captures (MVV-LVA), promotions, killers, history
        killers = self.killers[ply] if ply < 160 else [None, None]
        k0, k1 = killers[0], killers[1]
        ordered = self._ordered(pos, board, tt_move, k0, k1)

        ep = pos[6]
        best = -INF
        best_move = None
        legal = 0
        orig_alpha = alpha
        futile = (static is not None and depth <= 2 and static + 120 * depth <= alpha and alpha > -MATE_LOWER)
        aligned = ALIGNED[ksq]
        lmp_limit = LMP_COUNT[depth] if (depth <= 3 and not pv_node and not in_check) else 0
        hist = self.hist
        self.path_set.add(pos)
        try:
            for s, m in ordered:
                i, j, prom = m
                p = board[i]
                child = make_move(pos, m)
                if in_check or p == "K" or aligned[i] or (j == ep and p == "P"):
                    # our king is 'k' in the rotated child position
                    if attacked_by_upper(child[0], 119 - (j if p == "K" else ksq)):
                        continue
                legal += 1
                q = board[j]
                quiet = q == "." and not prom
                gives_check = None
                if quiet and legal > 1 and (futile or (lmp_limit and legal > lmp_limit)):
                    cb = child[0]
                    gives_check = attacked(cb, cb.find("K"))
                    if not gives_check:
                        continue  # futility / late move pruning of quiet moves
                new_hm = 0 if (p == "P" or q != ".") else hm + 1
                if legal == 1:
                    score = -self.search(child, depth - 1, -beta, -alpha, ply + 1, new_hm, True)
                else:
                    r = 0
                    if depth >= 3 and quiet and legal > 3 and not in_check and s < 790000:
                        if gives_check is None:
                            cb = child[0]
                            gives_check = attacked(cb, cb.find("K"))
                        if not gives_check:
                            r = 1 if legal <= 8 else 2
                            if pv_node:
                                r -= 1
                    score = -self.search(child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, new_hm, True)
                    if score > alpha and (r or (pv_node and score < beta)):
                        score = -self.search(child, depth - 1, -beta, -alpha, ply + 1, new_hm, True)
                if score > best:
                    best = score
                    best_move = m
                    if score > alpha:
                        alpha = score
                        if score >= beta:
                            if quiet and ply < 160:
                                if k0 != m:
                                    killers[1] = k0
                                    killers[0] = m
                                hist[m] = hist.get(m, 0) + depth * depth
                            break
        finally:
            self.path_set.discard(pos)

        if legal == 0:
            if in_check:
                return -(MATE - ply)
            return -self.contempt if ply % 2 == 0 else self.contempt

        if best >= beta:
            flag = LOWER_B
        elif best > orig_alpha:
            flag = EXACT
        else:
            flag = UPPER_B
        sc = best
        if sc > MATE_LOWER:
            sc += ply
        elif sc < -MATE_LOWER:
            sc -= ply
        if len(TT) > TT_MAX:
            TT.clear()
        TT[pos] = (depth, flag, sc, best_move if flag != UPPER_B else tt_move)
        return best

    # ------------------------------------------------------------- root
    def root(self, pos, legal_moves, soft_time, hard_time, max_depth=64):
        """Iterative deepening over the legal root moves (engine format)."""
        start = time.perf_counter()
        self.deadline = start + hard_time
        board = pos[0]
        order = list(legal_moves)
        order.sort(key=lambda m: -(MVV[board[m[1]]] * 10 - LVA[board[m[0]]]) if board[m[1]] != "." else 0)
        entry = TT.get(pos)
        if entry is not None and entry[3] in order:
            order.remove(entry[3])
            order.insert(0, entry[3])
        best_move = order[0]
        best_score = -INF
        completed = 0
        scores = {}
        try:
            for depth in range(1, max_depth + 1):
                alpha, beta = -INF, INF
                it_best, it_score = None, -INF
                self.path_set = {pos}
                for idx, m in enumerate(order):
                    child = make_move(pos, m)
                    p = board[m[0]]
                    q = board[m[1]]
                    new_hm = 0 if (p == "P" or q != ".") else self.root_hm + 1
                    if idx == 0:
                        score = -self.search(child, depth - 1, -beta, -alpha, 1, new_hm, True)
                    else:
                        score = -self.search(child, depth - 1, -alpha - 1, -alpha, 1, new_hm, True)
                        if score > alpha:
                            score = -self.search(child, depth - 1, -beta, -alpha, 1, new_hm, True)
                    scores[m] = score
                    if score > it_score:
                        it_score, it_best = score, m
                        if score > alpha:
                            alpha = score
                            if idx > 0 or depth > 1:
                                best_move, best_score = m, score  # trust a new best move at once
                best_move, best_score = it_best, it_score
                completed = depth
                order.sort(key=lambda m: scores.get(m, -INF), reverse=True)
                TT[pos] = (depth, EXACT, best_score, best_move)
                if abs(best_score) >= MATE_LOWER or len(order) == 1:
                    break
                if time.perf_counter() - start > soft_time:
                    break
        except TimeUp:
            pass
        return best_move, best_score, completed


# =====================================================================================
# Game state across calls (module level variables survive within one game)
# =====================================================================================
_game = {"history": None, "pos_list": None, "last_remaining": None, "last_spent": None, "overhead": 0.003}

# Opening book: empty in this version, so no book moves are played. Key: the first four FEN fields.
# ---- opening book (generated) ----
OPENING_BOOK = {}
# ---- end of opening book ----


def _replay(history):
    """Engine positions for every position reached in the game so far."""
    g = _game
    if g["history"] is not None and history[:len(g["history"])] == g["history"]:
        positions = g["pos_list"]
        done = len(g["history"])
    else:
        positions = [pos_from_fen(chess.STARTING_FEN)]
        done = 0
    for k in range(done, len(history)):
        positions.append(make_move(positions[-1], uci_to_move(history[k], k % 2 == 0)))
    g["history"] = list(history)
    g["pos_list"] = positions
    return positions


def _repetition_keys(history, pos, root_hm):
    """Earlier positions of this game (since the last capture or pawn move).

    Any of them reached again inside the search is scored as a draw, so the engine
    avoids repetitions when it is better and looks for them when it is worse.
    """
    keys = set()
    if not history:
        return keys
    try:
        positions = _replay(history)
    except Exception:
        _game["history"] = None
        return keys
    if positions[-1][0] != pos[0]:
        return keys  # the game did not start from the initial position
    for k in range(max(0, len(positions) - 1 - root_hm), len(positions) - 1):
        key = positions[k]
        keys.add(key)
        if key[6]:
            keys.add(key[:6] + (0,))
    return keys


def _book_key(fen):
    return " ".join(fen.split()[:4])


RESERVE_S = 0.5          # never planned to be spent (slower machines need the margin)
MOVES_TO_GO = 26         # share of the remaining clock spent on one move


def _time_budget(remaining, ply, t0):
    """(soft, hard) seconds for this move. soft: no new iteration after it; hard: abort."""
    oh = _game["overhead"]
    usable = remaining - RESERVE_S - (time.perf_counter() - t0)
    if usable <= 0.05:
        # emergency: tiny fixed slices so that even hundreds of moves fit in what is left
        slice_ = max(0.0015, min(0.02, (remaining - 0.15) / 60.0 - oh))
        return slice_ * 0.4, slice_
    target = usable / MOVES_TO_GO - oh
    if target < 0.003:
        target = 0.003
    soft = target * 0.5
    hard = min(target * 2.5, usable * 0.2)
    return soft, max(hard, 0.003)


def act(observation):
    t0 = time.perf_counter()
    legal_uci = observation["legal_moves"]
    remaining = float(observation.get("time_remaining_s") or 5.0)
    g = _game
    # learn the per-move overhead from our own clock readings
    if g["last_remaining"] is not None:
        charged = g["last_remaining"] - remaining
        extra = charged - g["last_spent"]
        if -0.05 < extra < 0.2:
            g["overhead"] = max(0.001, 0.7 * g["overhead"] + 0.3 * extra)
    move = legal_uci[0]
    try:
        move = _choose(observation, legal_uci, remaining, t0)
    except Exception:
        pass
    g["last_remaining"] = remaining
    g["last_spent"] = time.perf_counter() - t0
    return {"move": move}


def _choose(observation, legal_uci, remaining, t0):
    if len(legal_uci) == 1:
        return legal_uci[0]
    fen = observation["fen"]
    book = OPENING_BOOK.get(_book_key(fen))
    if book and book in legal_uci:
        return book
    white = fen.split()[1] == "w"
    pos = pos_from_fen(fen)
    root_hm = int(fen.split()[4])
    history_keys = _repetition_keys(observation.get("history") or [], pos, root_hm)
    legal = []
    for u in legal_uci:
        m = uci_to_move(u, white)
        if m[2] in ("", "Q", "N"):
            legal.append(m)
    if not legal:
        return legal_uci[0]
    soft, hard = _time_budget(remaining, int(observation.get("ply", 0)), t0)
    contempt = CONTEMPT
    opp = observation.get("opponent_time_remaining_s")
    if opp is not None and float(opp) < 1.0 and float(opp) < 0.4 * remaining:
        contempt = 80  # the rival is short of time: keep the game going instead of repeating
    searcher = Search(history_keys, root_hm, contempt)
    move, score, depth = searcher.root(pos, legal, soft, hard)
    uci = move_to_uci(move, white)
    return uci if uci in legal_uci else legal_uci[0]


# =====================================================================================
# Textbook algorithms. These use python-chess and the
# same evaluation as the engine, converted to White's point of view.
# =====================================================================================
MATE_SCORE = 100000.0


def _evaluate_board(board):
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    score = evaluate_pos(pos_from_fen(board.fen()))
    return float(score if board.turn == chess.WHITE else -score)


def evaluate(fen):
    """Heuristic score of a position, from White's point of view (higher favours White).

    Features: material and piece-square tables (tapered between middle game and end
    game), pawn structure (doubled, isolated, passed pawns), king shelter, rooks on open
    files, bishop pair, tempo, and end-game knowledge (draw scaling, mop-up).
    Checkmate = +-100000, draw = 0.
    """
    return _evaluate_board(chess.Board(fen))


def minimax(fen, depth):
    """Plain minimax to a fixed depth, scoring leaf positions with evaluate().

    Returns {"value": score, "nodes": positions_visited} (root included).
    """
    board = chess.Board(fen)
    counter = [0]

    def rec(d):
        counter[0] += 1
        if d == 0 or board.is_game_over():
            return _evaluate_board(board)
        values = []
        for move in list(board.legal_moves):
            board.push(move)
            values.append(rec(d - 1))
            board.pop()
        return max(values) if board.turn == chess.WHITE else min(values)

    value = rec(depth)
    return {"value": value, "nodes": counter[0]}


def alphabeta(fen, depth):
    """The same search with alpha-beta pruning (and captures searched first).

    Returns {"value": score, "nodes": positions_visited}; the value equals minimax's.
    """
    board = chess.Board(fen)
    counter = [0]

    def rec(d, alpha, beta):
        counter[0] += 1
        if d == 0 or board.is_game_over():
            return _evaluate_board(board)
        moves = sorted(board.legal_moves, key=lambda m: (not board.is_capture(m), m.promotion is None))
        if board.turn == chess.WHITE:
            best = -float("inf")
            for move in moves:
                board.push(move)
                best = max(best, rec(d - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, best)
                if alpha >= beta:
                    break  # Black will never allow this line
        else:
            best = float("inf")
            for move in moves:
                board.push(move)
                best = min(best, rec(d - 1, alpha, beta))
                board.pop()
                beta = min(beta, best)
                if alpha >= beta:
                    break  # White will never allow this line
        return best

    value = rec(depth, -float("inf"), float("inf"))
    return {"value": value, "nodes": counter[0]}
