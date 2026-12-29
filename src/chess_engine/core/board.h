/* Bitboard position, magic move generation, make-move and static exchange evaluation. */
#ifndef BOARD_H
#define BOARD_H
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t U64;
typedef uint16_t Move; /* from | to << 6 | promotion << 12 | kind << 14 */
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NONE = 12 };
enum { NORMAL, PROMO, EP, CASTLE };
#define FROM(m) ((m) & 63)
#define TO(m) (((m) >> 6) & 63)
#define PROMO_PIECE(m) ((((m) >> 12) & 3) + KNIGHT)
#define KIND(m) ((m) >> 14)
#define MOVE(f, t, p, k) ((Move)((f) | ((t) << 6) | ((p) << 12) | ((k) << 14)))
#define BIT(s) (1ULL << (s))
#define LSB(b) __builtin_ctzll(b)
#define COUNT(b) __builtin_popcountll(b)
#define FILE_A 0x0101010101010101ULL
#define FILE_H 0x8080808080808080ULL
#define RANK_1 0xFFULL
#define MAX_MOVES 256

typedef struct {
    U64 pieces[6], colour[2];
    U64 key, pawn_key, side_key[2]; /* side_key: non-pawn pieces of each colour */
    U64 checkers, pinned;
    uint8_t board[64]; /* type + 6 * colour, NONE if empty */
    uint8_t stm, castling, halfmove;
    int8_t ep;
} Pos;

typedef struct { U64 mask, magic; U64 *att; int shift; } Magic;
static Magic ROOK_M[64], BISHOP_M[64];
static U64 ROOK_T[102400], BISHOP_T[5248];
static U64 PAWN_ATT[2][64], KNIGHT_ATT[64], KING_ATT[64], BETWEEN[64][64], LINE[64][64];
static U64 Z_PIECE[12][64], Z_CASTLE[16], Z_EP[8], Z_STM;
static uint8_t CASTLE_MASK[64];

static inline U64 rng(U64 *s) { /* xorshift64* */
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return *s * 2685821657736338717ULL;
}
static inline int pop(U64 *b) { int s = LSB(*b); *b &= *b - 1; return s; }

static U64 slide(int sq, U64 occ, int bishop) {
    static const int D[2][4][2] = {{{0, 1}, {0, -1}, {1, 0}, {-1, 0}}, {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
    U64 a = 0;
    for (int d = 0; d < 4; d++) {
        int f = sq % 8 + D[bishop][d][0], r = sq / 8 + D[bishop][d][1];
        for (; f >= 0 && f < 8 && r >= 0 && r < 8; f += D[bishop][d][0], r += D[bishop][d][1]) {
            a |= BIT(r * 8 + f);
            if (occ & BIT(r * 8 + f)) break;
        }
    }
    return a;
}

static inline U64 bishop_att(int s, U64 occ) {
    const Magic *m = &BISHOP_M[s];
    return m->att[((occ & m->mask) * m->magic) >> m->shift];
}
static inline U64 rook_att(int s, U64 occ) {
    const Magic *m = &ROOK_M[s];
    return m->att[((occ & m->mask) * m->magic) >> m->shift];
}

static void init_magics(Magic *M, U64 *table, int bishop) {
    static U64 occ[4096], ref[4096];
    static int epoch[4096];
    U64 seed = 0x9E3779B97F4A7C15ULL;
    int stamp = 0;
    memset(epoch, 0, sizeof epoch);
    for (int s = 0; s < 64; s++) {
        U64 edges = ((RANK_1 | RANK_1 << 56) & ~(RANK_1 << (s & 56))) | ((FILE_A | FILE_H) & ~(FILE_A << (s & 7)));
        Magic *m = &M[s];
        m->mask = slide(s, 0, bishop) & ~edges;
        int bits = COUNT(m->mask), n = 0;
        m->shift = 64 - bits;
        m->att = table;
        table += 1 << bits;
        U64 b = 0;
        do { occ[n] = b; ref[n++] = slide(s, b, bishop); b = (b - m->mask) & m->mask; } while (b);
        for (int i = 0; i < n;) {
            do m->magic = rng(&seed) & rng(&seed) & rng(&seed);
            while (COUNT((m->mask * m->magic) >> 56) < 6);
            stamp++;
            for (i = 0; i < n; i++) {
                unsigned idx = (occ[i] * m->magic) >> m->shift;
                if (epoch[idx] < stamp) { epoch[idx] = stamp; m->att[idx] = ref[i]; }
                else if (m->att[idx] != ref[i]) break;
            }
        }
    }
}

static void init_board(void) {
    init_magics(ROOK_M, ROOK_T, 0);
    init_magics(BISHOP_M, BISHOP_T, 1);
    static const int N[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    for (int s = 0; s < 64; s++) {
        int f = s % 8, r = s / 8;
        for (int i = 0; i < 8; i++) {
            int a = f + N[i][0], b = r + N[i][1];
            if (a >= 0 && a < 8 && b >= 0 && b < 8) KNIGHT_ATT[s] |= BIT(b * 8 + a);
        }
        for (int a = f - 1; a <= f + 1; a++)
            for (int b = r - 1; b <= r + 1; b++)
                if (a >= 0 && a < 8 && b >= 0 && b < 8 && (a != f || b != r)) KING_ATT[s] |= BIT(b * 8 + a);
        if (r < 7) PAWN_ATT[0][s] = (f ? BIT(s + 7) : 0) | (f < 7 ? BIT(s + 9) : 0);
        if (r > 0) PAWN_ATT[1][s] = (f ? BIT(s - 9) : 0) | (f < 7 ? BIT(s - 7) : 0);
        CASTLE_MASK[s] = 15;
    }
    CASTLE_MASK[4] = 12; CASTLE_MASK[7] = 14; CASTLE_MASK[0] = 13;
    CASTLE_MASK[60] = 3; CASTLE_MASK[63] = 11; CASTLE_MASK[56] = 7;
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++) {
            if (a == b) continue;
            for (int k = 0; k < 2; k++)
                if (slide(a, 0, k) & BIT(b)) {
                    LINE[a][b] = (slide(a, 0, k) & slide(b, 0, k)) | BIT(a) | BIT(b);
                    BETWEEN[a][b] = slide(a, BIT(b), k) & slide(b, BIT(a), k);
                }
        }
    U64 s = 0x1234567890ABCDEFULL;
    for (int p = 0; p < 12; p++) for (int q = 0; q < 64; q++) Z_PIECE[p][q] = rng(&s);
    for (int i = 0; i < 16; i++) Z_CASTLE[i] = rng(&s);
    for (int i = 0; i < 8; i++) Z_EP[i] = rng(&s);
    Z_STM = rng(&s);
}

static inline U64 attackers(const Pos *p, int s, U64 occ) {
    return (PAWN_ATT[1][s] & p->pieces[PAWN] & p->colour[0]) | (PAWN_ATT[0][s] & p->pieces[PAWN] & p->colour[1]) |
           (KNIGHT_ATT[s] & p->pieces[KNIGHT]) | (KING_ATT[s] & p->pieces[KING]) |
           (bishop_att(s, occ) & (p->pieces[BISHOP] | p->pieces[QUEEN])) |
           (rook_att(s, occ) & (p->pieces[ROOK] | p->pieces[QUEEN]));
}
static inline int king_sq(const Pos *p, int c) { return LSB(p->pieces[KING] & p->colour[c]); }

static void set_checks(Pos *p) {
    int us = p->stm, k = king_sq(p, us);
    U64 occ = p->colour[0] | p->colour[1], them = p->colour[!us];
    p->checkers = attackers(p, k, occ) & them;
    p->pinned = 0;
    U64 snipers = them & ((rook_att(k, them) & (p->pieces[ROOK] | p->pieces[QUEEN])) |
                          (bishop_att(k, them) & (p->pieces[BISHOP] | p->pieces[QUEEN])));
    while (snipers) {
        U64 b = BETWEEN[k][pop(&snipers)] & p->colour[us];
        if (b && !(b & (b - 1))) p->pinned |= b;
    }
}

static inline void toggle(Pos *p, int pc, int s) {
    int c = pc >= 6, t = pc - 6 * c;
    p->pieces[t] ^= BIT(s);
    p->colour[c] ^= BIT(s);
    U64 z = Z_PIECE[pc][s];
    p->key ^= z;
    if (t == PAWN) p->pawn_key ^= z; else p->side_key[c] ^= z;
}

static int parse_fen(Pos *p, const char *fen) {
    memset(p, 0, sizeof *p);
    memset(p->board, NONE, 64);
    int s = 56;
    for (; *fen && *fen != ' '; fen++) {
        if (*fen == '/') s -= 16;
        else if (*fen >= '1' && *fen <= '8') s += *fen - '0';
        else {
            const char *l = "PNBRQKpnbrqk", *q = strchr(l, *fen);
            if (!q || s < 0 || s > 63) return 0;
            p->board[s] = q - l;
            toggle(p, q - l, s++);
        }
    }
    if (COUNT(p->pieces[KING] & p->colour[0]) != 1 || COUNT(p->pieces[KING] & p->colour[1]) != 1) return 0;
    char stm = 'w', castle[8] = "-", ep[8] = "-";
    int hm = 0;
    sscanf(fen, " %c %7s %7s %d", &stm, castle, ep, &hm);
    p->stm = stm == 'b';
    for (char *c = castle; *c; c++) {
        if (*c == 'K' && p->board[4] == KING && p->board[7] == ROOK) p->castling |= 1;
        if (*c == 'Q' && p->board[4] == KING && p->board[0] == ROOK) p->castling |= 2;
        if (*c == 'k' && p->board[60] == 6 + KING && p->board[63] == 6 + ROOK) p->castling |= 4;
        if (*c == 'q' && p->board[60] == 6 + KING && p->board[56] == 6 + ROOK) p->castling |= 8;
    }
    p->ep = -1;
    if (ep[0] >= 'a' && ep[0] <= 'h' && (ep[1] == '3' || ep[1] == '6')) {
        int e = ep[0] - 'a' + 8 * (ep[1] - '1');
        if (PAWN_ATT[!p->stm][e] & p->pieces[PAWN] & p->colour[p->stm]) p->ep = e;
    }
    p->halfmove = hm > 250 ? 250 : hm;
    p->key ^= Z_CASTLE[p->castling] ^ (p->ep >= 0 ? Z_EP[p->ep & 7] : 0) ^ (p->stm ? Z_STM : 0);
    set_checks(p);
    return 1;
}

/* Pieces added and removed by a move, for the network's incremental update. */
typedef struct { int n_add, n_sub; uint8_t add_pc[2], add_sq[2], sub_pc[3], sub_sq[3]; } Delta;

static void make_move(const Pos *o, Pos *p, Move m, Delta *d) {
    *p = *o;
    int us = o->stm, f = FROM(m), t = TO(m), kind = KIND(m), pc = o->board[f], cap = o->board[t];
    d->n_add = d->n_sub = 0;
#define SUB(P, S) do { toggle(p, P, S); d->sub_pc[d->n_sub] = P; d->sub_sq[d->n_sub++] = S; } while (0)
#define ADD(P, S) do { toggle(p, P, S); d->add_pc[d->n_add] = P; d->add_sq[d->n_add++] = S; } while (0)
    p->key ^= Z_CASTLE[p->castling] ^ (p->ep >= 0 ? Z_EP[p->ep & 7] : 0) ^ Z_STM;
    p->ep = -1;
    p->halfmove = o->halfmove < 250 ? o->halfmove + 1 : 250;
    if (cap != NONE) { SUB(cap, t); p->halfmove = 0; }
    SUB(pc, f);
    p->board[f] = NONE;
    int placed = kind == PROMO ? PROMO_PIECE(m) + 6 * us : pc;
    ADD(placed, t);
    p->board[t] = placed;
    if (pc % 6 == PAWN) {
        p->halfmove = 0;
        if (kind == EP) { int c = t ^ 8; SUB(6 * !us, c); p->board[c] = NONE; }
        else if ((f ^ t) == 16) {
            int e = (f + t) / 2;
            if (PAWN_ATT[us][e] & p->pieces[PAWN] & p->colour[!us]) p->ep = e;
        }
    } else if (kind == CASTLE) {
        int rf = t > f ? t + 1 : t - 2, rt = t > f ? t - 1 : t + 1;
        SUB(ROOK + 6 * us, rf); p->board[rf] = NONE;
        ADD(ROOK + 6 * us, rt); p->board[rt] = ROOK + 6 * us;
    }
    p->castling &= CASTLE_MASK[f] & CASTLE_MASK[t];
    p->key ^= Z_CASTLE[p->castling] ^ (p->ep >= 0 ? Z_EP[p->ep & 7] : 0);
    p->stm = !us;
    set_checks(p);
#undef SUB
#undef ADD
}

static void make_null(const Pos *o, Pos *p) {
    *p = *o;
    p->key ^= Z_STM ^ (p->ep >= 0 ? Z_EP[p->ep & 7] : 0);
    p->ep = -1;
    p->stm ^= 1;
    p->halfmove++;
    set_checks(p);
}

static inline Move *pawn_moves(Move *l, int f, int t) {
    if (t >= 56 || t < 8) for (int k = 3; k >= 0; k--) *l++ = MOVE(f, t, k, PROMO);
    else *l++ = MOVE(f, t, 0, NORMAL);
    return l;
}

/* Pseudo-legal moves that already answer a check; legal() removes the rest. noisy: captures and promotions. */
static int gen_moves(const Pos *p, Move *list, int noisy) {
    Move *l = list;
    int us = p->stm, k = king_sq(p, us), up = us ? -8 : 8;
    U64 own = p->colour[us], them = p->colour[!us], occ = own | them, b, a;
    U64 kt = KING_ATT[k] & ~own & (noisy ? them : ~0ULL);
    while (kt) *l++ = MOVE(k, pop(&kt), 0, NORMAL);
    if (p->checkers & (p->checkers - 1)) return l - list;
    U64 target = p->checkers ? BETWEEN[k][LSB(p->checkers)] | p->checkers : ~0ULL;
    U64 tq = target & ~own & (noisy ? them : ~0ULL), last = us ? RANK_1 : RANK_1 << 56;
    b = p->pieces[PAWN] & own;
    while (b) {
        int f = pop(&b);
        a = PAWN_ATT[us][f] & them & target;
        while (a) l = pawn_moves(l, f, pop(&a));
        int t = f + up;
        if (!(occ & BIT(t))) {
            if ((target & BIT(t)) && (!noisy || (last & BIT(t)))) l = pawn_moves(l, f, t);
            if (!noisy && (f >> 3) == (us ? 6 : 1) && !(occ & BIT(t + up)) && (target & BIT(t + up)))
                *l++ = MOVE(f, t + up, 0, NORMAL);
        }
    }
    if (p->ep >= 0 && (target & (BIT(p->ep) | BIT(p->ep ^ 8)))) {
        a = PAWN_ATT[!us][p->ep] & p->pieces[PAWN] & own;
        while (a) *l++ = MOVE(pop(&a), p->ep, 0, EP);
    }
#define PIECE(T, ATT) b = p->pieces[T] & own; while (b) { int f = pop(&b); a = (ATT) & tq; while (a) *l++ = MOVE(f, pop(&a), 0, NORMAL); }
    PIECE(KNIGHT, KNIGHT_ATT[f])
    PIECE(BISHOP, bishop_att(f, occ))
    PIECE(ROOK, rook_att(f, occ))
    PIECE(QUEEN, bishop_att(f, occ) | rook_att(f, occ))
#undef PIECE
    if (!noisy && !p->checkers) {
        int r = us ? 56 : 0;
        if ((p->castling & (us ? 4 : 1)) && !(occ & (BIT(r + 5) | BIT(r + 6))) && !(attackers(p, r + 5, occ) & them))
            *l++ = MOVE(k, r + 6, 0, CASTLE);
        if ((p->castling & (us ? 8 : 2)) && !(occ & (BIT(r + 1) | BIT(r + 2) | BIT(r + 3))) && !(attackers(p, r + 3, occ) & them))
            *l++ = MOVE(k, r + 2, 0, CASTLE);
    }
    return l - list;
}

static int legal(const Pos *p, Move m) {
    int us = p->stm, f = FROM(m), t = TO(m), k = king_sq(p, us);
    U64 occ = p->colour[0] | p->colour[1], them = p->colour[!us];
    if (KIND(m) == EP) {
        occ = (occ ^ BIT(f) ^ BIT(t ^ 8)) | BIT(t);
        return !(rook_att(k, occ) & them & (p->pieces[ROOK] | p->pieces[QUEEN])) &&
               !(bishop_att(k, occ) & them & (p->pieces[BISHOP] | p->pieces[QUEEN]));
    }
    if (f == k) return !(attackers(p, t, occ ^ BIT(f)) & them);
    return !(p->pinned & BIT(f)) || (LINE[k][f] & BIT(t));
}

static int is_capture(const Pos *p, Move m) { return p->board[TO(m)] != NONE || KIND(m) == EP; }

static const int SEE_VALUE[13] = {100, 320, 330, 500, 950, 20000, 100, 320, 330, 500, 950, 20000, 0};

/* Does the exchange on the target square win at least `threshold`? */
static int see_ge(const Pos *p, Move m, int threshold) {
    int f = FROM(m), t = TO(m), kind = KIND(m);
    if (kind == CASTLE) return threshold <= 0;
    int gain = kind == EP ? 100 : SEE_VALUE[p->board[t]], next = SEE_VALUE[p->board[f]];
    if (kind == PROMO) { next = SEE_VALUE[PROMO_PIECE(m)]; gain += next - 100; }
    int bal = gain - threshold;
    if (bal < 0) return 0;
    bal -= next;
    if (bal >= 0) return 1;
    U64 occ = (p->colour[0] | p->colour[1]) ^ BIT(f);
    if (kind == EP) occ ^= BIT(t ^ 8);
    occ |= BIT(t);
    U64 diag = p->pieces[BISHOP] | p->pieces[QUEEN], orth = p->pieces[ROOK] | p->pieces[QUEEN];
    U64 att = attackers(p, t, occ) & occ;
    int side = !p->stm;
    for (;;) {
        U64 mine = att & p->colour[side];
        if (!mine) break;
        int pt = PAWN;
        while (!(mine & p->pieces[pt])) pt++;
        side = !side;
        bal = -bal - 1 - SEE_VALUE[pt];
        if (bal >= 0) {
            if (pt == KING && (att & p->colour[side])) side = !side;
            break;
        }
        occ ^= BIT(LSB(mine & p->pieces[pt]));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) att |= bishop_att(t, occ) & diag;
        if (pt == ROOK || pt == QUEEN) att |= rook_att(t, occ) & orth;
        att &= occ;
    }
    return side != p->stm;
}

static int insufficient(const Pos *p) {
    if (p->pieces[PAWN] | p->pieces[ROOK] | p->pieces[QUEEN]) return 0;
    return COUNT(p->colour[0] | p->colour[1]) <= 3;
}

static U64 perft(const Pos *p, int depth) {
    Move l[MAX_MOVES];
    int n = gen_moves(p, l, 0);
    U64 total = 0;
    for (int i = 0; i < n; i++) {
        if (!legal(p, l[i])) continue;
        if (depth <= 1) { total++; continue; }
        Pos q; Delta d;
        make_move(p, &q, l[i], &d);
        total += perft(&q, depth - 1);
    }
    return total;
}

static char *move_str(Move m, char *s) {
    s[0] = 'a' + FROM(m) % 8; s[1] = '1' + FROM(m) / 8; s[2] = 'a' + TO(m) % 8; s[3] = '1' + TO(m) / 8;
    s[4] = KIND(m) == PROMO ? "nbrq"[PROMO_PIECE(m) - KNIGHT] : 0; s[5] = 0;
    return s;
}
static Move parse_move(const Pos *p, const char *s) {
    Move l[MAX_MOVES]; char b[6];
    int n = gen_moves(p, l, 0);
    for (int i = 0; i < n; i++) if (!strcmp(move_str(l[i], b), s) && legal(p, l[i])) return l[i];
    return 0;
}
#endif
