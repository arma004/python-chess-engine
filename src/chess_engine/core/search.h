/* Principal variation search with the usual modern selectivity, and Lazy SMP. */
#ifndef SEARCH_H
#define SEARCH_H
#include "nnue.h"

#define MAX_PLY 128
#define INF 32000
#define MATE 31000
#define MATE_BOUND (MATE - 2 * MAX_PLY)
#define NO_EVAL (-32001)
#define HIST_MAX 16384
#define CORR_SIZE 16384
enum { UPPER = 1, LOWER = 2, EXACT = 3 };

/* Switches for ablation matches: a set bit turns the technique off. */
enum { OFF_NULL = 1, OFF_LMR = 2, OFF_SINGULAR = 4, OFF_CORR = 8, OFF_RFP = 16, OFF_LMP = 32, OFF_SEE = 64,
       OFF_FUTILITY = 128, OFF_CONT = 256, OFF_NET = 512, OFF_PROBCUT = 1024 };

/* Tunable numbers: name, value, minimum, maximum. training/spsa.py optimises them in self-play. */
#define PARAMS(X) \
    X(rfp_margin, 81, 30, 150) X(rfp_depth, 8, 4, 12) X(razor_base, 270, 50, 500) X(razor_mult, 245, 80, 500) \
    X(null_base, 5, 3, 6) X(null_div, 225, 80, 400) X(null_margin, 108, -50, 300) X(probcut, 214, 80, 350) \
    X(lmp_base, 7, 1, 10) X(fut_base, 101, 20, 250) X(fut_mult, 95, 30, 180) X(hist_prune, 6972, 2000, 14000) \
    X(see_quiet, 17, 8, 60) X(see_noisy, 97, 30, 180) X(sing_mult, 178, 50, 400) X(sing_double, 20, 3, 60) \
    X(lmr_base, 957, 200, 1500) X(lmr_div, 203, 140, 350) X(lmr_pv, 684, 0, 2500) X(lmr_cut, 1510, 0, 3000) \
    X(lmr_improving, 459, 0, 1500) X(lmr_noisy, 637, 0, 2000) X(lmr_hist, 13370, 5000, 28000) X(lmr_killer, 976, 0, 2500) \
    X(qs_futility, 136, 40, 350) X(bonus_mult, 199, 60, 350) X(bonus_max, 1768, 700, 3500) \
    X(malus_mult, 198, 60, 400) X(malus_max, 1824, 500, 3500) X(corr_div, 415, 150, 900) X(asp, 10, 5, 40)
enum {
#define X(n, v, lo, hi) P_##n,
    PARAMS(X)
#undef X
    N_PARAMS
};
static const int PARAM_INFO[N_PARAMS][3] = {
#define X(n, v, lo, hi) {v, lo, hi},
    PARAMS(X)
#undef X
};
static const char *PARAM_NAME[N_PARAMS] = {
#define X(n, v, lo, hi) #n,
    PARAMS(X)
#undef X
};
static int DEFAULT_PARAMS[N_PARAMS];
#define P(n) (t->params[P_##n])

typedef struct { _Atomic U64 key, data; } Entry; /* data: move 16, score 16, eval 16, depth 8, bound 2, pv 1, age 5 */
typedef struct { Entry *e; U64 n; uint8_t age; } Table;

typedef struct {
    double soft, hard;     /* seconds, 0 = no limit */
    U64 soft_nodes, nodes; /* 0 = no limit */
    int depth;
} Limits;

typedef int16_t PieceTo[12][64];
typedef struct { Move move, excluded, killer[2]; int eval, piece, cutoffs, dext; PieceTo *cont; } Stack;

typedef struct Thread {
    Pos pos[MAX_PLY + 8];
    Acc acc[MAX_PLY + 8];
    Stack stack_[MAX_PLY + 12];
    Move pv[MAX_PLY + 2][MAX_PLY + 2];
    int pv_len[MAX_PLY + 2];
    int16_t quiet[2][4096], capture[12][64][6];
    PieceTo cont[13][64];
    Move counter[12][64];
    int16_t corr[3][2][CORR_SIZE];
    U64 keys[1024 + MAX_PLY];
    int n_keys; /* positions of the game before the root */
    U64 nodes, root_nodes[4096];
    const Net *net;
    Table *tt;
    unsigned off;
    const int *params;
    Limits lim;
    double start;
    _Atomic int *stop;
    int id, seldepth, depth_done, score, root_depth;
    Move best;
    void (*info)(int, int, int, U64, double, const char *);
} Thread;

static int LN2[64][64]; /* 1024 * ln(depth) * ln(move number) */

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void init_search(void) {
    for (int i = 0; i < N_PARAMS; i++) DEFAULT_PARAMS[i] = PARAM_INFO[i][0];
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++) {
            LN2[d][m] = 1024 * log(d) * log(m);
        }
}
static int tt_alloc(Table *t, int mb) {
    free(t->e);
    t->n = (U64)mb * 1024 * 1024 / sizeof(Entry);
    t->e = calloc(t->n, sizeof(Entry));
    t->age = 0;
    return t->e != NULL;
}
static inline Entry *tt_slot(const Table *t, U64 key) { return &t->e[(U64)(((__uint128_t)key * t->n) >> 64)]; }
static inline int to_tt(int s, int ply) { return s >= MATE_BOUND ? s + ply : s <= -MATE_BOUND ? s - ply : s; }
static inline int from_tt(int s, int ply) { return s >= MATE_BOUND ? s - ply : s <= -MATE_BOUND ? s + ply : s; }

typedef struct { int hit; Move move; int score, eval, depth, bound, pv; } TTData;
static TTData tt_probe(const Table *t, U64 key, int ply) {
    Entry *e = tt_slot(t, key);
    U64 d = atomic_load_explicit(&e->data, memory_order_relaxed), k = atomic_load_explicit(&e->key, memory_order_relaxed);
    TTData r = {0, 0, 0, NO_EVAL, -9, 0, 0};
    if ((k ^ d) != key || !d) return r;
    r.hit = 1; r.move = d; r.score = from_tt((int16_t)(d >> 16), ply); r.eval = (int16_t)(d >> 32);
    r.depth = (int8_t)(d >> 48); r.bound = (d >> 56) & 3; r.pv = (d >> 58) & 1;
    if (r.eval == -32001 + 0) r.eval = NO_EVAL;
    return r;
}
static void tt_store(Table *t, U64 key, int ply, Move m, int score, int eval, int depth, int bound, int pv) {
    Entry *e = tt_slot(t, key);
    U64 d = atomic_load_explicit(&e->data, memory_order_relaxed), k = atomic_load_explicit(&e->key, memory_order_relaxed);
    int same = (k ^ d) == key;
    if (same && !m) m = (Move)d;
    if (same && bound != EXACT && (d >> 59) == t->age && depth + 4 + 2 * pv <= (int8_t)(d >> 48)) return;
    U64 n = (U64)m | (U64)(uint16_t)(int16_t)to_tt(score, ply) << 16 | (U64)(uint16_t)(int16_t)eval << 32 |
            (U64)(uint8_t)(int8_t)depth << 48 | (U64)bound << 56 | (U64)(pv & 1) << 58 | (U64)(t->age & 31) << 59;
    atomic_store_explicit(&e->key, key ^ n, memory_order_relaxed);
    atomic_store_explicit(&e->data, n, memory_order_relaxed);
}

static inline void bump(int16_t *h, int bonus) { *h += bonus - *h * abs(bonus) / HIST_MAX; }
static inline int clampi(int x, int a, int b) { return x < a ? a : x > b ? b : x; }

static void thread_clear(Thread *t) {
    memset(t->quiet, 0, sizeof t->quiet);
    memset(t->capture, 0, sizeof t->capture);
    memset(t->cont, 0, sizeof t->cont);
    memset(t->counter, 0, sizeof t->counter);
    memset(t->corr, 0, sizeof t->corr);
}

static int raw_eval(Thread *t, int ply) {
    const Pos *p = &t->pos[ply];
    int e = t->net && !(t->off & OFF_NET) ? net_eval(t->net, p, t->acc, ply) : hand_eval(p);
    return clampi(e, -MATE_BOUND + 1, MATE_BOUND - 1);
}
static inline int16_t *corr_slot(Thread *t, const Pos *p, int k) {
    U64 key = k == 0 ? p->pawn_key : p->side_key[k - 1];
    return &t->corr[k][p->stm][key & (CORR_SIZE - 1)];
}
static int corrected(Thread *t, int ply, int raw) {
    const Pos *p = &t->pos[ply];
    int c = 0;
    if (!(t->off & OFF_CORR)) for (int k = 0; k < 3; k++) c += *corr_slot(t, p, k);
    int e = raw * (220 - p->halfmove) / 220 + c / P(corr_div);
    return clampi(e, -MATE_BOUND + 1, MATE_BOUND - 1);
}

static void do_move(Thread *t, int ply, Move m) {
    Acc *a = &t->acc[ply + 1];
    Stack *s = &t->stack_[ply + 4];
    const Pos *p = &t->pos[ply];
    make_move(p, &t->pos[ply + 1], m, &a->d);
    a->computed[0] = a->computed[1] = a->refresh[0] = a->refresh[1] = 0;
    int pc = p->board[FROM(m)];
    if (pc % 6 == KING && ((FROM(m) ^ TO(m)) & 4)) a->refresh[p->stm] = 1;
    s->move = m; s->piece = pc; s->cont = &t->cont[pc][TO(m)];
    t->keys[t->n_keys + ply + 1] = t->pos[ply + 1].key;
    t->nodes++;
    __builtin_prefetch(tt_slot(t->tt, t->pos[ply + 1].key));
}

static int is_draw(Thread *t, int ply) {
    const Pos *p = &t->pos[ply];
    if (insufficient(p)) return 1;
    if (p->halfmove >= 100) {
        if (!p->checkers) return 1;
        Move l[MAX_MOVES];
        int n = gen_moves(p, l, 0);
        for (int i = 0; i < n; i++) if (legal(p, l[i])) return 1;
        return 0;
    }
    int at = t->n_keys + ply, seen = 0;
    for (int i = 4; i <= p->halfmove && i <= at; i += 2)
        if (t->keys[at - i] == p->key && (i < ply || ++seen == 2)) return 1;
    return 0;
}

static void check_limits(Thread *t) {
    if (t->id || t->root_depth <= 1) return;
    if ((t->lim.nodes && t->nodes >= t->lim.nodes) || (t->lim.hard > 0 && now() - t->start >= t->lim.hard))
        atomic_store(t->stop, 1);
}
#define STOPPED(t) atomic_load_explicit((t)->stop, memory_order_relaxed)

static int quiet_score(Thread *t, int ply, Move m) {
    const Pos *p = &t->pos[ply];
    int pc = p->board[FROM(m)], to = TO(m), s = 2 * t->quiet[p->stm][m & 4095];
    if (!(t->off & OFF_CONT)) for (int k = 1; k <= 4; k += k == 1 ? 1 : 2) {
        PieceTo *c = t->stack_[ply + 4 - k].cont;
        if (c) s += (k == 1 ? 2 : 1) * (*c)[pc][to];
    }
    return s;
}
static inline int16_t *capture_slot(Thread *t, const Pos *p, Move m) {
    int cap = p->board[TO(m)];
    return &t->capture[p->board[FROM(m)]][TO(m)][cap == NONE ? PAWN : cap % 6];
}

static void score_moves(Thread *t, int ply, const Move *l, int *sc, int n, Move ttm) {
    const Pos *p = &t->pos[ply];
    const Stack *s = &t->stack_[ply + 4], *prev = s - 1;
    Move counter = prev->move ? t->counter[prev->piece][TO(prev->move)] : 0;
    for (int i = 0; i < n; i++) {
        Move m = l[i];
        if (m == ttm) sc[i] = 1 << 30;
        else if (is_capture(p, m) || KIND(m) == PROMO) {
            int cap = KIND(m) == EP ? PAWN : p->board[TO(m)];
            int v = 16 * SEE_VALUE[cap] + *capture_slot(t, p, m) / 4;
            if (KIND(m) == PROMO) v += PROMO_PIECE(m) == QUEEN ? 12000 : -40000000;
            sc[i] = v + (see_ge(p, m, -*capture_slot(t, p, m) / 128) ? 20000000 : -20000000);
        } else if (m == s->killer[0]) sc[i] = 19000000;
        else if (m == s->killer[1]) sc[i] = 18000000;
        else if (m == counter) sc[i] = 17000000;
        else sc[i] = quiet_score(t, ply, m);
    }
}
static inline Move pick(Move *l, int *sc, int n, int i) {
    int b = i;
    for (int j = i + 1; j < n; j++) if (sc[j] > sc[b]) b = j;
    Move m = l[b]; l[b] = l[i]; l[i] = m;
    int s = sc[b]; sc[b] = sc[i]; sc[i] = s;
    return m;
}

static int qsearch(Thread *t, int ply, int alpha, int beta) {
    const Pos *p = &t->pos[ply];
    int pv = beta - alpha > 1, in_check = p->checkers != 0;
    if (!(t->nodes & 1023)) check_limits(t);
    if (STOPPED(t)) return 0;
    if (ply > t->seldepth) t->seldepth = ply;
    if (is_draw(t, ply)) return 0;
    if (ply >= MAX_PLY - 1) return in_check ? 0 : corrected(t, ply, raw_eval(t, ply));
    TTData tt = tt_probe(t->tt, p->key, ply);
    if (!pv && tt.hit && (tt.bound == EXACT || tt.bound == (tt.score >= beta ? LOWER : UPPER))) return tt.score;
    int best = -INF, raw = NO_EVAL, old = alpha, futile = -INF;
    if (!in_check) {
        raw = tt.eval != NO_EVAL ? tt.eval : raw_eval(t, ply);
        best = corrected(t, ply, raw);
        if (tt.hit && abs(tt.score) < MATE_BOUND && (tt.bound == EXACT || tt.bound == (tt.score > best ? LOWER : UPPER))) best = tt.score;
        if (best >= beta) {
            if (!tt.hit) tt_store(t->tt, p->key, ply, 0, best, raw, -1, LOWER, 0);
            return best;
        }
        if (best > alpha) alpha = best;
        futile = best + P(qs_futility);
    }
    Move l[MAX_MOVES], bm = 0;
    int sc[MAX_MOVES], n = gen_moves(p, l, !in_check), count = 0;
    score_moves(t, ply, l, sc, n, tt.move);
    for (int i = 0; i < n; i++) {
        Move m = pick(l, sc, n, i);
        if (!legal(p, m)) continue;
        count++;
        if (best > -MATE_BOUND) {
            if (in_check && !is_capture(p, m) && count > 1) break; /* one quiet evasion is enough once we are safe */
            if (!in_check) {
                if (sc[i] < -1000000) break; /* losing captures */
                if (KIND(m) != PROMO && futile + SEE_VALUE[p->board[TO(m)]] <= alpha && !see_ge(p, m, 1)) {
                    if (futile > best) best = futile;
                    continue;
                }
                if (!see_ge(p, m, -30)) continue;
            }
        }
        do_move(t, ply, m);
        int s = -qsearch(t, ply + 1, -beta, -alpha);
        if (STOPPED(t)) return 0;
        if (s > best) {
            best = s;
            if (s > alpha) { alpha = s; bm = m; }
            if (s >= beta) break;
        }
    }
    if (in_check && !count) return -MATE + ply;
    tt_store(t->tt, p->key, ply, bm, best, raw, in_check ? 0 : -1, best >= beta ? LOWER : best > old && pv ? EXACT : UPPER, tt.pv);
    return best;
}

static void reward_quiet(Thread *t, int ply, Move m, int bonus) {
    const Pos *p = &t->pos[ply];
    bump(&t->quiet[p->stm][m & 4095], bonus);
    for (int k = 1; k <= 4; k += k == 1 ? 1 : 2) {
        PieceTo *c = t->stack_[ply + 4 - k].cont;
        if (c) bump(&(*c)[p->board[FROM(m)]][TO(m)], bonus);
    }
}

static int search(Thread *t, int ply, int depth, int alpha, int beta, int cut) {
    const Pos *p = &t->pos[ply];
    Stack *s = &t->stack_[ply + 4];
    int pv = beta - alpha > 1, root = ply == 0, in_check = p->checkers != 0;
    t->pv_len[ply] = 0;
    if (depth <= 0) return qsearch(t, ply, alpha, beta);
    if (!(t->nodes & 1023)) check_limits(t);
    if (STOPPED(t)) return 0;
    if (ply > t->seldepth) t->seldepth = ply;
    if (!root) {
        if (is_draw(t, ply)) return 0;
        if (ply >= MAX_PLY - 1) return in_check ? 0 : corrected(t, ply, raw_eval(t, ply));
        if (alpha < -MATE + ply) alpha = -MATE + ply;
        if (beta > MATE - ply - 1) beta = MATE - ply - 1;
        if (alpha >= beta) return alpha;
    }
    Move excluded = s->excluded;
    TTData tt = {0, 0, 0, NO_EVAL, -9, 0, 0};
    if (!excluded) tt = tt_probe(t->tt, p->key, ply);
    if (root && t->best && t->depth_done) tt.move = t->best;
    int tt_pv = pv || tt.pv;
    int tt_noisy = tt.move && (is_capture(p, tt.move) || KIND(tt.move) == PROMO);
    if (!pv && !excluded && tt.hit && tt.depth >= depth && p->halfmove < 90 &&
        (tt.bound == EXACT || tt.bound == (tt.score >= beta ? LOWER : UPPER))) {
        return tt.score;
    }
    int raw = NO_EVAL, eval, improving = 0;
    (s + 1)->killer[0] = (s + 1)->killer[1] = 0;
    (s + 2)->cutoffs = 0;
    if (in_check) eval = s->eval = NO_EVAL;
    else if (excluded) eval = s->eval;
    else {
        raw = tt.eval != NO_EVAL ? tt.eval : raw_eval(t, ply);
        eval = s->eval = corrected(t, ply, raw);
        if (!tt.hit) tt_store(t->tt, p->key, ply, 0, 0, raw, -2, 0, tt_pv);
        if (tt.hit && abs(tt.score) < MATE_BOUND && (tt.bound == EXACT || tt.bound == (tt.score > eval ? LOWER : UPPER)) && tt.bound) eval = tt.score;
    }
    if (!in_check) {
        if (ply >= 2 && (s - 2)->eval != NO_EVAL) improving = s->eval > (s - 2)->eval;
        else if (ply >= 4 && (s - 4)->eval != NO_EVAL) improving = s->eval > (s - 4)->eval;
        else improving = 1;
    }
    U64 big = p->colour[p->stm] & ~(p->pieces[PAWN] | p->pieces[KING]);

    if (!pv && !in_check && !excluded && abs(beta) < MATE_BOUND) {
        /* reverse futility pruning */
        if (!(t->off & OFF_RFP) && depth <= P(rfp_depth) && eval - P(rfp_margin) * (depth - improving) >= beta && eval < MATE_BOUND)
            return beta + (eval - beta) / 3;
        /* razoring */
        if (!(t->off & OFF_FUTILITY) && depth <= 3 && eval + P(razor_base) + P(razor_mult) * depth < alpha) {
            int v = qsearch(t, ply, alpha, alpha + 1);
            if (v <= alpha) return v;
        }
        /* null move */
        if (!(t->off & OFF_NULL) && depth >= 3 && eval >= beta && s->eval >= beta - 15 * depth + P(null_margin) && (s - 1)->move && big) {
            int r = P(null_base) + depth / 4 + clampi((eval - beta) / P(null_div), 0, 3);
            s->move = 0; s->piece = 0; s->cont = NULL;
            make_null(p, &t->pos[ply + 1]);
            Acc *a = &t->acc[ply + 1];
            a->d.n_add = a->d.n_sub = 0;
            a->computed[0] = a->computed[1] = a->refresh[0] = a->refresh[1] = 0;
            t->keys[t->n_keys + ply + 1] = t->pos[ply + 1].key;
            t->nodes++;
            int v = -search(t, ply + 1, depth - r, -beta, -beta + 1, !cut);
            if (STOPPED(t)) return 0;
            if (v >= beta) return v >= MATE_BOUND ? beta : v;
        }
        /* probcut: a good capture that already beats a raised beta at low depth */
        int pb = beta + P(probcut) - 50 * improving;
        if (!(t->off & OFF_PROBCUT) && depth >= 5 && !(tt.hit && tt.depth >= depth - 3 && tt.score < pb)) {
            Move l[MAX_MOVES]; int sc[MAX_MOVES], n = gen_moves(p, l, 1);
            score_moves(t, ply, l, sc, n, tt_noisy ? tt.move : 0);
            for (int i = 0; i < n; i++) {
                Move m = pick(l, sc, n, i);
                if (sc[i] < 0) break;
                if (!see_ge(p, m, pb - s->eval) || !legal(p, m)) continue;
                do_move(t, ply, m);
                int v = -qsearch(t, ply + 1, -pb, -pb + 1);
                if (v >= pb) v = -search(t, ply + 1, depth - 4, -pb, -pb + 1, !cut);
                if (STOPPED(t)) return 0;
                if (v >= pb) { tt_store(t->tt, p->key, ply, m, v, raw, depth - 3, LOWER, tt_pv); return v; }
            }
        }
    }
    /* internal iterative reduction */
    if (depth >= 4 && !tt.move && !excluded && (pv || cut)) depth--;

    Move l[MAX_MOVES], bm = 0, quiets[64], caps[32];
    int sc[MAX_MOVES], n = gen_moves(p, l, 0), count = 0, nq = 0, nc = 0, best = -INF, old = alpha;
    score_moves(t, ply, l, sc, n, tt.move);
    for (int i = 0; i < n; i++) {
        Move m = pick(l, sc, n, i);
        if (m == excluded || !legal(p, m)) continue;
        count++;
        int quiet = !is_capture(p, m) && KIND(m) != PROMO;
        int hist = quiet ? quiet_score(t, ply, m) : *capture_slot(t, p, m) * 2;
        int ln2 = LN2[depth > 63 ? 63 : depth][count > 63 ? 63 : count];
        int red = quiet ? P(lmr_base) + ln2 * 100 / P(lmr_div) : 100 + ln2 * 100 / 340;
        if (!root && best > -MATE_BOUND && big) {
            int lmr_depth = clampi(depth - red / 1024 + hist / 12000, 0, 64);
            if (quiet) {
                if (!(t->off & OFF_LMP) && depth <= 8 && count > (P(lmp_base) + depth * depth) / (2 - improving)) break;
                if (!(t->off & OFF_FUTILITY) && !in_check && lmr_depth <= 7 && s->eval + P(fut_base) + P(fut_mult) * lmr_depth <= alpha) break;
                if (!(t->off & OFF_FUTILITY) && depth <= 4 && hist < -P(hist_prune) * depth) continue;
                if (!(t->off & OFF_SEE) && lmr_depth <= 8 && !see_ge(p, m, -P(see_quiet) * lmr_depth * lmr_depth)) continue;
            } else if (!(t->off & OFF_SEE) && depth <= 7 && !see_ge(p, m, -P(see_noisy) * depth)) continue;
        }
        /* singular extension: is the table move the only good one? */
        int ext = 0;
        if (!(t->off & OFF_SINGULAR) && !root && m == tt.move && !excluded && depth >= 7 && ply < 2 * t->root_depth &&
            tt.depth >= depth - 3 && (tt.bound & LOWER) && abs(tt.score) < MATE_BOUND) {
            int sb = tt.score - P(sing_mult) * depth / 100;
            s->excluded = m;
            int v = search(t, ply, (depth - 1) / 2, sb - 1, sb, cut);
            s->excluded = 0;
            if (STOPPED(t)) return 0;
            if (v < sb) { ext = 1; if (!pv && v < sb - P(sing_double) && s->dext < 6) ext = 2; }
            else if (sb >= beta) return sb; /* several moves beat beta */
            else if (tt.score >= beta) ext = -2;
            else if (cut) ext = -1;
        }
        U64 before = t->nodes;
        do_move(t, ply, m);
        (s + 1)->dext = s->dext + (ext == 2);
        int nd = depth - 1 + ext, v = -INF;
        if (depth >= 2 && count > 1 + root && !(t->off & OFF_LMR)) {
            int r = red;
            if (!quiet && sc[i] > 1000000) r -= 1024;
            r -= tt_pv * P(lmr_pv);
            r += cut * P(lmr_cut);
            r += !improving * P(lmr_improving);
            r += (tt_noisy && quiet) * P(lmr_noisy);
            r += ((s + 1)->cutoffs > 3) * 768;
            if (t->pos[ply + 1].checkers) r -= 1024;
            if (m == s->killer[0] || m == s->killer[1]) r -= P(lmr_killer);
            r -= hist * 1024 / P(lmr_hist);
            int d = clampi(nd - r / 1024, 1, nd + pv);
            v = -search(t, ply + 1, d, -alpha - 1, -alpha, 1);
            if (v > alpha && d < nd) {
                nd += v > best + 50 + 2 * nd && !root;
                nd -= v < best + 8;
                if (d < nd) v = -search(t, ply + 1, nd, -alpha - 1, -alpha, !cut);
            }
        } else if (!pv || count > 1) v = -search(t, ply + 1, nd, -alpha - 1, -alpha, !cut);
        if (pv && (count == 1 || v > alpha)) v = -search(t, ply + 1, nd, -beta, -alpha, 0);
        if (STOPPED(t)) return 0;
        if (root) t->root_nodes[m & 4095] += t->nodes - before;
        if (v > best) {
            best = v;
            if (v > alpha) {
                bm = m;
                if (pv) {
                    t->pv[ply][0] = m;
                    memcpy(t->pv[ply] + 1, t->pv[ply + 1], t->pv_len[ply + 1] * sizeof(Move));
                    t->pv_len[ply] = t->pv_len[ply + 1] + 1;
                }
                if (v >= beta) { s->cutoffs++; break; }
                alpha = v;
                if (depth > 2 && depth < 12 && abs(v) < MATE_BOUND) depth--;
            }
        }
        if (m != bm) { if (quiet) { if (nq < 64) quiets[nq++] = m; } else if (nc < 32) caps[nc++] = m; }
    }
    if (!count) return excluded ? alpha : in_check ? -MATE + ply : 0;
    if (bm && best >= beta) {
        int bonus = clampi(P(bonus_mult) * depth - 80, 0, P(bonus_max)), malus = clampi(P(malus_mult) * depth - 60, 0, P(malus_max)) / (1 + nq / 12);
        if (!is_capture(p, bm) && KIND(bm) != PROMO) {
            if (s->killer[0] != bm) { s->killer[1] = s->killer[0]; s->killer[0] = bm; }
            if ((s - 1)->move) t->counter[(s - 1)->piece][TO((s - 1)->move)] = bm;
            reward_quiet(t, ply, bm, bonus);
            for (int i = 0; i < nq; i++) reward_quiet(t, ply, quiets[i], -malus);
        } else bump(capture_slot(t, p, bm), bonus);
        for (int i = 0; i < nc; i++) bump(capture_slot(t, p, caps[i]), -malus);
    }
    int bound = best >= beta ? LOWER : pv && best > old ? EXACT : UPPER;
    if (!excluded) {
        tt_store(t->tt, p->key, ply, bm, best, raw, depth, bound, tt_pv);
        if (!in_check && !(bm && is_capture(p, bm)) && abs(best) < MATE_BOUND &&
            !(bound == LOWER && best <= s->eval) && !(bound == UPPER && best >= s->eval)) {
            int b = clampi((best - s->eval) * depth * 8, -4096, 4096);
            for (int k = 0; k < 3; k++) bump(corr_slot(t, p, k), b);
        }
    }
    return best;
}

static void prepare_root(Thread *t, const Pos *p, const U64 *keys, int n_keys) {
    if (n_keys > 1000) { keys += n_keys - 1000; n_keys = 1000; }
    t->pos[0] = *p;
    memcpy(t->keys, keys, n_keys * sizeof *keys);
    t->n_keys = n_keys;
    t->keys[n_keys] = p->key;
    memset(t->stack_, 0, sizeof t->stack_);
    memset(t->root_nodes, 0, sizeof t->root_nodes);
    memset(&t->acc[0], 0, sizeof t->acc[0]);
    t->acc[0].refresh[0] = t->acc[0].refresh[1] = 1;
    t->nodes = 0; t->depth_done = 0; t->score = 0; t->best = 0; t->seldepth = 0;
}

/* Iterative deepening with aspiration windows. Fills best, score and depth_done. */
static void think(Thread *t) {
    int stable = 0, prev = 0, max = t->lim.depth ? t->lim.depth : MAX_PLY - 8;
    Move l[MAX_MOVES], last = 0, only = 0;
    int n = gen_moves(&t->pos[0], l, 0), n_legal = 0;
    for (int i = 0; i < n; i++) if (legal(&t->pos[0], l[i])) { if (!n_legal++) only = l[i]; }
    if (!n_legal) return;
    t->best = only;
    for (int depth = 1; depth <= max; depth++) {
        t->root_depth = depth;
        int delta = P(asp) + abs(prev) / 40, a = -INF, b = INF, v, d = depth;
        if (depth >= 4) { a = prev - delta < -INF ? -INF : prev - delta; b = prev + delta > INF ? INF : prev + delta; }
        for (;;) {
            v = search(t, 0, d < 1 ? 1 : d, a, b, 0);
            if (STOPPED(t)) break;
            if (v <= a) { b = (a + b) / 2; a = v - delta < -INF ? -INF : v - delta; d = depth; }
            else if (v >= b) { b = v + delta > INF ? INF : v + delta; if (d > depth - 3) d--; if (t->pv_len[0]) t->best = t->pv[0][0]; }
            else break;
            delta += delta / 2;
        }
        if (STOPPED(t)) {
            /* a new best move found in the unfinished iteration was searched deeper than the old one */
            break;
        }
        if (t->pv_len[0]) t->best = t->pv[0][0];
        int drop = prev - v;
        t->score = prev = v;
        t->depth_done = depth;
        stable = t->best == last ? stable + 1 : 0;
        last = t->best;
        if (t->id) continue;
        double used = now() - t->start;
        if (t->info) {
            char line[1024]; int k = 0;
            for (int i = 0; i < t->pv_len[0] && k < 1000; i++) { char m[6]; k += sprintf(line + k, "%s%s", i ? " " : "", move_str(t->pv[0][i], m)); }
            line[k] = 0;
            t->info(depth, t->seldepth, v, t->nodes, used, line);
        }
        if (t->lim.soft_nodes && t->nodes >= t->lim.soft_nodes) break;
        if (t->lim.soft > 0) {
            if (n_legal == 1) break;
            double share = (double)t->root_nodes[t->best & 4095] / (double)(t->nodes + 1);
            double f = (1.55 - share) * 1.35 * (1.25 - 0.06 * (stable > 8 ? 8 : stable)) * (1.0 + clampi(drop, 0, 60) / 100.0);
            if (depth >= 6 && used >= t->lim.soft * f) break;
        }
    }
}
#endif
