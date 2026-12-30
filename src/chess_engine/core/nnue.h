/* Evaluation: an efficiently updatable neural network, plus the hand-set evaluation it was bootstrapped from.
 *
 * Network: (768 -> HIDDEN) x 2 -> 8 output buckets, squared clipped ReLU. Inputs are (piece, square) seen from
 * each side, mirrored so that the own king stands on files a-d. Output buckets depend on the piece count. */
#ifndef NNUE_H
#define NNUE_H
#include "board.h"
#include "hce_tables.h"

#define HIDDEN 256
#define BUCKETS 8
#define QA 255
#define QB 64
#define EVAL_SCALE 400

typedef struct {
    int16_t ft[768][HIDDEN];
    int16_t ft_bias[HIDDEN];
    int16_t out[BUCKETS][2 * HIDDEN];
    int32_t out_bias[BUCKETS];
} Net;

typedef struct {
    _Alignas(64) int16_t v[2][HIDDEN];
    Delta d;
    uint8_t computed[2], refresh[2];
} Acc;

static inline int feature(int persp, int mirror, int pc, int s) {
    int c = pc >= 6;
    return (c != persp) * 384 + (pc - 6 * c) * 64 + (s ^ (persp ? 56 : 0) ^ mirror);
}
static inline int mirror_of(const Pos *p, int c) { return (king_sq(p, c) & 7) >= 4 ? 7 : 0; }

static void acc_refresh(const Net *n, const Pos *p, Acc *a, int c) {
    int mir = mirror_of(p, c);
    int16_t *v = a->v[c];
    memcpy(v, n->ft_bias, sizeof n->ft_bias);
    U64 occ = p->colour[0] | p->colour[1];
    while (occ) {
        int s = pop(&occ);
        const int16_t *w = n->ft[feature(c, mir, p->board[s], s)];
        for (int i = 0; i < HIDDEN; i++) v[i] += w[i];
    }
    a->computed[c] = 1;
}

static void acc_apply(const Net *n, const Acc *from, Acc *to, int c, int mir) {
    const Delta *d = &to->d;
    const int16_t *src = from->v[c];
    int16_t *v = to->v[c];
#define W(PC, SQ) n->ft[feature(c, mir, PC, SQ)]
    if (!d->n_sub && !d->n_add) memcpy(v, src, sizeof to->v[c]);
    else {
        const int16_t *a0 = W(d->add_pc[0], d->add_sq[0]), *s0 = W(d->sub_pc[0], d->sub_sq[0]);
        if (d->n_sub == 1) for (int i = 0; i < HIDDEN; i++) v[i] = src[i] + a0[i] - s0[i];
        else {
            const int16_t *s1 = W(d->sub_pc[1], d->sub_sq[1]);
            if (d->n_add == 1) for (int i = 0; i < HIDDEN; i++) v[i] = src[i] + a0[i] - s0[i] - s1[i];
            else {
                const int16_t *a1 = W(d->add_pc[1], d->add_sq[1]);
                for (int i = 0; i < HIDDEN; i++) v[i] = src[i] + a0[i] + a1[i] - s0[i] - s1[i];
            }
        }
    }
#undef W
    to->computed[c] = 1;
}

/* pos[] and acc[] are the stacks of the current line; only what is needed gets computed. */
static int net_eval(const Net *n, const Pos *p, Acc *acc, int ply) {
    for (int c = 0; c < 2; c++) {
        int j = ply;
        while (!acc[j].computed[c] && !acc[j].refresh[c] && j > 0) j--;
        if (!acc[j].computed[c]) acc_refresh(n, p, &acc[ply], c);
        else for (int mir = mirror_of(p, c); j < ply; j++) acc_apply(n, &acc[j], &acc[j + 1], c, mir);
    }
    int b = (COUNT(p->colour[0] | p->colour[1]) - 1) / 4;
    int32_t sum = 0;
    for (int side = 0; side < 2; side++) {
        const int16_t *v = acc[ply].v[side ? !p->stm : p->stm], *w = n->out[b] + side * HIDDEN;
        for (int i = 0; i < HIDDEN; i++) {
            int16_t x = v[i] < 0 ? 0 : v[i] > QA ? QA : v[i];
            sum += (int32_t)(int16_t)(x * w[i]) * x;
        }
    }
    return (int)(((int64_t)(sum / QA) + n->out_bias[b]) * EVAL_SCALE / (QA * QB));
}

static int hand_eval(const Pos *p) {
    static const int PASSED[8] = {0, 5, 10, 20, 40, 70, 120, 0};
    int mg = 0, eg = 0, phase = 0;
    static const int PH[6] = {0, 1, 1, 2, 4, 0};
    for (int c = 0; c < 2; c++) {
        int m = 0, e = 0;
        U64 pawns = p->pieces[PAWN] & p->colour[c], theirs = p->pieces[PAWN] & p->colour[!c];
        for (int t = 0; t < 6; t++) {
            U64 b = p->pieces[t] & p->colour[c];
            phase += PH[t] * COUNT(b);
            while (b) { int s = pop(&b) ^ (c ? 56 : 0); m += HCE_MG[t][s]; e += HCE_EG[t][s]; }
        }
        if (COUNT(p->pieces[BISHOP] & p->colour[c]) >= 2) { m += 25; e += 45; }
        U64 b = pawns;
        while (b) {
            int s = pop(&b), f = s & 7, r = s >> 3;
            U64 file = FILE_A << f, near = (f ? file >> 1 : 0) | (f < 7 ? file << 1 : 0);
            U64 ahead = c ? (r ? ~0ULL >> (64 - 8 * r) : 0) : (r < 7 ? ~0ULL << (8 * r + 8) : 0);
            if (!(theirs & (file | near) & ahead)) { int rr = c ? 7 - r : r; m += PASSED[rr] / 2; e += PASSED[rr]; }
            if (pawns & file & ahead) { m -= 8; e -= 18; }
            if (!(pawns & near)) { m -= 12; e -= 12; }
        }
        U64 occ = p->colour[0] | p->colour[1];
        b = p->pieces[BISHOP] & p->colour[c]; while (b) { int k = 4 * COUNT(bishop_att(pop(&b), occ)); m += k; e += k; }
        b = p->pieces[ROOK] & p->colour[c]; while (b) { int k = COUNT(rook_att(pop(&b), occ)); m += 2 * k; e += 4 * k; }
        if (c) { mg -= m; eg -= e; } else { mg += m; eg += e; }
    }
    if (phase > 24) phase = 24;
    int s = (mg * phase + eg * (24 - phase)) / 24;
    return (p->stm ? -s : s) + 10;
}
#endif
