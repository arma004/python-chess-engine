/* Library interface: search, self-play data generation, engine matches and training batches. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "search.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static pthread_once_t once = PTHREAD_ONCE_INIT;
static void init_all(void) { init_board(); init_search(); }

API void core_init(void) { pthread_once(&once, init_all); }
API int net_bytes(void) { return sizeof(Net); }
API int net_hidden(void) { return HIDDEN; }

API int param_count(void) { return N_PARAMS; }
API const char *param_info(int i, int *value, int *lo, int *hi) {
    *value = PARAM_INFO[i][0]; *lo = PARAM_INFO[i][1]; *hi = PARAM_INFO[i][2];
    return PARAM_NAME[i];
}

API U64 core_perft(const char *fen, int depth) {
    Pos p;
    return parse_fen(&p, fen) ? perft(&p, depth) : 0;
}

/* ------------------------------------------------------------------ engine */
typedef struct {
    Table tt;
    Net *net;
    Thread **threads;
    int n;
    unsigned off;
    _Atomic int stop;
} Engine;

API Engine *engine_new(int mb, int threads, const void *net) {
    core_init();
    Engine *e = calloc(1, sizeof *e);
    if (net) { e->net = malloc(sizeof(Net)); memcpy(e->net, net, sizeof(Net)); }
    tt_alloc(&e->tt, mb);
    e->n = threads;
    e->threads = calloc(threads, sizeof *e->threads);
    for (int i = 0; i < threads; i++) if (posix_memalign((void **)&e->threads[i], 64, sizeof(Thread))) return NULL; else memset(e->threads[i], 0, sizeof(Thread));
    return e;
}
API void engine_free(Engine *e) {
    for (int i = 0; i < e->n; i++) free(e->threads[i]);
    free(e->threads); free(e->net); free(e->tt.e); free(e);
}
API void engine_new_game(Engine *e) {
    memset(e->tt.e, 0, e->tt.n * sizeof(Entry));
    for (int i = 0; i < e->n; i++) thread_clear(e->threads[i]);
}
API void engine_set_off(Engine *e, unsigned off) { e->off = off; }
API void engine_stop(Engine *e) { atomic_store(&e->stop, 1); }

static void *think_thread(void *t) { think(t); return NULL; }

/* Plays the moves (UCI, separated by spaces) from fen and searches. Returns 0 if the input is invalid or the game is over. */
API int engine_search(Engine *e, const char *fen, const char *moves, double soft, double hard, U64 nodes, int depth,
                      void (*info)(int, int, int, U64, double, const char *), char *best, int *score, int *reached, U64 *total) {
    double start = now();
    Pos p, q; Delta d;
    if (!parse_fen(&p, fen)) return 0;
    U64 *keys = malloc(sizeof(U64) * (strlen(moves) / 4 + 2));
    int n = 0;
    char *copy = strdup(moves), *save = NULL;
    for (char *m = strtok_r(copy, " ", &save); m; m = strtok_r(NULL, " ", &save)) {
        Move mv = parse_move(&p, m);
        if (!mv) { free(copy); free(keys); return 0; }
        keys[n++] = p.key;
        make_move(&p, &q, mv, &d);
        p = q;
    }
    free(copy);
    atomic_store(&e->stop, 0);
    e->tt.age = (e->tt.age + 1) & 31;
    pthread_t id[256];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    for (int i = 0; i < e->n; i++) {
        Thread *t = e->threads[i];
        prepare_root(t, &p, keys, n);
        t->id = i; t->net = e->net; t->tt = &e->tt; t->off = e->off; t->params = DEFAULT_PARAMS; t->stop = &e->stop; t->start = start;
        t->lim = (Limits){soft, hard, 0, nodes, depth};
        t->info = i ? NULL : info;
        pthread_create(&id[i], &attr, think_thread, t);
    }
    free(keys);
    pthread_join(id[0], NULL);
    atomic_store(&e->stop, 1);
    for (int i = 1; i < e->n; i++) pthread_join(id[i], NULL);
    *total = 0;
    for (int i = 0; i < e->n; i++) *total += e->threads[i]->nodes;
    Thread *t = e->threads[0];
    if (!t->best) return 0;
    move_str(t->best, best);
    *score = t->score; *reached = t->depth_done;
    return 1;
}

/* Static evaluation in centipawns for the side to move. */
API int core_eval(const void *net, const char *fen) {
    core_init();
    Pos p;
    if (!parse_fen(&p, fen)) return 0;
    if (!net) return hand_eval(&p);
    Net *n; if (posix_memalign((void **)&n, 64, sizeof *n)) return 0;
    memcpy(n, net, sizeof *n);
    static _Thread_local Acc a;
    memset(&a, 0, sizeof a);
    a.refresh[0] = a.refresh[1] = 1;
    int v = net_eval(n, &p, &a, 0);
    free(n);
    return v;
}

/* Walks random games and compares the incremental with a fresh evaluation, and the hash keys. Returns mismatches. */
API int core_selftest(const void *net, int games, U64 seed) {
    core_init();
    Net *n; if (posix_memalign((void **)&n, 64, sizeof *n)) return -1;
    memcpy(n, net, sizeof *n);
    Acc *acc; if (posix_memalign((void **)&acc, 64, 420 * sizeof(Acc))) return -1;
    Pos *pos = malloc(420 * sizeof(Pos));
    int bad = 0;
    for (int g = 0; g < games; g++) {
        parse_fen(&pos[0], "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        memset(&acc[0], 0, sizeof(Acc)); acc[0].refresh[0] = acc[0].refresh[1] = 1;
        for (int ply = 0; ply < 400; ply++) {
            Move l[MAX_MOVES]; int k = gen_moves(&pos[ply], l, 0), c = 0;
            for (int i = 0; i < k; i++) if (legal(&pos[ply], l[i])) l[c++] = l[i];
            if (!c) break;
            Move m = l[rng(&seed) % c];
            make_move(&pos[ply], &pos[ply + 1], m, &acc[ply + 1].d);
            memset(acc[ply + 1].computed, 0, 2); memset(acc[ply + 1].refresh, 0, 2);
            if (pos[ply].board[FROM(m)] % 6 == KING && ((FROM(m) ^ TO(m)) & 4)) acc[ply + 1].refresh[pos[ply].stm] = 1;
            if (rng(&seed) % 3) continue; /* leave gaps, as the search does */
            Acc fresh; memset(&fresh, 0, sizeof fresh); fresh.refresh[0] = fresh.refresh[1] = 1;
            if (net_eval(n, &pos[ply + 1], acc, ply + 1) != net_eval(n, &pos[ply + 1], &fresh, 0)) bad++;
            Pos *p = &pos[ply + 1];
            U64 key = Z_CASTLE[p->castling] ^ (p->ep >= 0 ? Z_EP[p->ep & 7] : 0) ^ (p->stm ? Z_STM : 0);
            for (int s = 0; s < 64; s++) if (p->board[s] != NONE) key ^= Z_PIECE[p->board[s]][s];
            if (key != p->key) bad++;
        }
    }
    free(n); free(acc); free(pos);
    return bad;
}

/* ------------------------------------------------------------------ self-play */
typedef struct { U64 occ; uint8_t pieces[16]; int16_t score; uint8_t result, stm, ply, pad[3]; } Record; /* 32 bytes; score, result for White */
_Static_assert(sizeof(Record) == 32, "record size");

typedef struct { const Net *net; unsigned off; const int *params; } Side;
typedef struct {
    Side side[2];
    int games, plies, idx, n_threads;
    U64 seed, soft_nodes, nodes;
    double movetime;
    FILE *out;
    pthread_mutex_t *lock;
    _Atomic int *next, *score; /* score[win, draw, loss] of side 0 */
    _Atomic int *pairs;        /* results of game pairs: 0, 0.5, 1, 1.5, 2 points */
    _Atomic long *written;
    int tt_kb;
} Job;

static int random_opening(Pos *p, U64 *keys, int plies, U64 *seed) {
    Pos q; Delta d;
    for (;;) {
        int n = 0;
        parse_fen(p, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        for (; n < plies; n++) {
            Move l[MAX_MOVES]; int k = gen_moves(p, l, 0), c = 0;
            for (int i = 0; i < k; i++) if (legal(p, l[i])) l[c++] = l[i];
            if (!c) break;
            keys[n] = p->key;
            make_move(p, &q, l[rng(seed) % c], &d);
            *p = q;
        }
        Move l[MAX_MOVES]; int k = gen_moves(p, l, 0), c = 0;
        for (int i = 0; i < k; i++) c += legal(p, l[i]);
        if (n == plies && c) return n;
    }
}

static void *worker(void *arg) {
    Job *j = arg;
    Thread *t[2]; Table tt[2] = {{0}, {0}}; _Atomic int stop = 0;
    int two = !j->out;
    for (int i = 0; i <= two; i++) {
        if (posix_memalign((void **)&t[i], 64, sizeof(Thread))) return NULL;
        memset(t[i], 0, sizeof(Thread));
        tt[i].n = (U64)j->tt_kb * 1024 / sizeof(Entry);
        tt[i].e = calloc(tt[i].n, sizeof(Entry));
    }
    if (!two) t[1] = t[0];
    U64 seed = (j->seed + 1) * 0x9E3779B97F4A7C15ULL + j->idx * 7919 + 1;
    static const int CAP = 800;
    U64 *keys = malloc(sizeof(U64) * 1024);
    Record *rec = malloc(sizeof(Record) * CAP);
    Pos open; U64 open_keys[64]; int open_n = 0;
    for (;;) {
        int g = atomic_fetch_add(j->next, two ? 2 : 1);
        if (g >= j->games) break;
        int pair = 0;
        for (int half = 0; half <= two; half++) {
            if (!half) {
                for (;;) { /* skip openings that are already decided */
                    open_n = random_opening(&open, open_keys, j->plies + (rng(&seed) & 1), &seed);
                    for (int i = 0; i <= two; i++) { memset(tt[i].e, 0, tt[i].n * sizeof(Entry)); thread_clear(t[i]); }
                    t[0]->net = j->side[0].net; t[0]->off = j->side[0].off; t[0]->params = j->side[0].params; t[0]->tt = &tt[0]; t[0]->stop = &stop; t[0]->id = 0;
                    t[0]->lim = (Limits){0, 0, 0, 20000, 8};
                    prepare_root(t[0], &open, open_keys, open_n);
                    atomic_store(&stop, 0); t[0]->start = now(); think(t[0]);
                    if (abs(t[0]->score) < (two ? 120 : 300)) break;
                }
            }
            for (int i = 0; i <= two; i++) { memset(tt[i].e, 0, tt[i].n * sizeof(Entry)); thread_clear(t[i]); }
            Pos p = open, q; Delta d;
            int n = open_n, res = -1, nrec = 0, win = 0, draw = 0; /* res for White: 0 loss, 1 draw, 2 win */
            memcpy(keys, open_keys, n * sizeof(U64));
            while (res < 0) {
                if (n >= CAP) { res = 1; break; }
                int s = two ? (p.stm ^ half) : 0; /* side 0 has White in the first half */
                Thread *x = t[s];
                x->net = j->side[s].net; x->off = j->side[s].off; x->params = j->side[s].params; x->tt = &tt[s]; x->stop = &stop; x->id = 0; x->info = NULL;
                x->lim = (Limits){0, j->movetime, j->soft_nodes, j->nodes, 0};
                tt[s].age = (tt[s].age + 1) & 31;
                prepare_root(x, &p, keys, n);
                if (n && is_draw(x, 0)) { res = 1; break; }
                atomic_store(&stop, 0);
                x->start = now();
                think(x);
                if (!x->best) { res = p.checkers ? (p.stm ? 2 : 0) : 1; break; }
                int w = p.stm ? -x->score : x->score;
                if (j->out && !p.checkers && !is_capture(&p, x->best) && KIND(x->best) != PROMO && abs(w) < 10000 && nrec < CAP) {
                    Record *r = &rec[nrec++];
                    memset(r, 0, sizeof *r);
                    r->occ = p.colour[0] | p.colour[1]; r->score = w; r->stm = p.stm; r->ply = n > 255 ? 255 : n;
                    U64 b = r->occ;
                    for (int i = 0; b; i++) { int sq = pop(&b); r->pieces[i / 2] |= p.board[sq] << (4 * (i & 1)); }
                }
                win = abs(w) > 1500 ? (w > 0 ? (win > 0 ? win + 1 : 1) : (win < 0 ? win - 1 : -1)) : 0;
                draw = n > 80 && abs(w) <= 6 ? draw + 1 : 0;
                if (abs(win) >= 5) res = win > 0 ? 2 : 0;
                else if (draw >= 12) res = 1;
                keys[n++] = p.key;
                make_move(&p, &q, x->best, &d);
                p = q;
            }
            if (two) {
                int mine = half ? 2 - res : res;
                atomic_fetch_add(&j->score[2 - mine], 1);
                pair += mine;
            } else {
                for (int i = 0; i < nrec; i++) rec[i].result = res;
                pthread_mutex_lock(j->lock);
                fwrite(rec, sizeof(Record), nrec, j->out);
                pthread_mutex_unlock(j->lock);
                atomic_fetch_add(j->written, nrec);
            }
        }
        if (two) atomic_fetch_add(&j->pairs[pair], 1);
    }
    for (int i = 0; i <= two; i++) { free(t[i]); free(tt[i].e); }
    free(keys); free(rec);
    return NULL;
}

static Net *net_copy(const void *n) {
    Net *c = NULL;
    if (n && !posix_memalign((void **)&c, 64, sizeof *c)) memcpy(c, n, sizeof *c);
    return c;
}
static void run_jobs(Job base, int threads) {
    pthread_t id[64]; Job j[64];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    for (int i = 0; i < threads; i++) { j[i] = base; j[i].idx = i; pthread_create(&id[i], &attr, worker, &j[i]); }
    for (int i = 0; i < threads; i++) pthread_join(id[i], NULL);
}

/* Self-play games appended to a file of training records. Returns the number of positions. */
API long core_selfplay(const void *net, const char *path, int games, U64 soft_nodes, int threads, U64 seed) {
    core_init();
    FILE *f = fopen(path, "ab");
    if (!f) return -1;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    _Atomic int next = 0; _Atomic long written = 0;
    Net *n = net_copy(net);
    Job b = {.side = {{n, 0, DEFAULT_PARAMS}, {n, 0, DEFAULT_PARAMS}}, .games = games, .plies = 8, .seed = seed, .soft_nodes = soft_nodes, .nodes = 8 * soft_nodes,
             .out = f, .lock = &lock, .next = &next, .written = &written, .tt_kb = 4096};
    run_jobs(b, threads);
    fclose(f); free(n);
    return written;
}

/* Match between two networks (NULL: hand-set evaluation) or feature sets, every opening played with both colours. */
API void core_match(const void *net0, unsigned off0, const int *par0, const void *net1, unsigned off1, const int *par1, int games, U64 nodes, double movetime,
                    int threads, U64 seed, int *wdl, int *pairs) {
    core_init();
    _Atomic int next = 0, score[3] = {0, 0, 0}, pp[5] = {0, 0, 0, 0, 0};
    Net *a = net_copy(net0), *c = net_copy(net1);
    Job b = {.side = {{a, off0, par0 ? par0 : DEFAULT_PARAMS}, {c, off1, par1 ? par1 : DEFAULT_PARAMS}}, .games = games, .plies = 8, .seed = seed, .soft_nodes = nodes, .nodes = 4 * nodes,
             .movetime = movetime, .next = &next, .score = score, .pairs = pp, .tt_kb = 16384};
    run_jobs(b, threads);
    for (int i = 0; i < 3; i++) wdl[i] = score[i];
    for (int i = 0; i < 5; i++) pairs[i] = pp[i];
    free(a); free(c);
}

/* ------------------------------------------------------------------ training batches */
/* Decodes records into feature indices: us and them, 32 per position, padded with 768. */
API void core_batch(const Record *r, const int64_t *index, int n, int32_t *us, int32_t *them, int64_t *bucket, float *score, float *result) {
    for (int i = 0; i < n; i++) {
        const Record *x = &r[index ? index[i] : i];
        U64 b = x->occ;
        int pc[32], sq[32], k = 0, king[2] = {0, 0};
        while (b && k < 32) {
            sq[k] = pop(&b);
            pc[k] = (x->pieces[k / 2] >> (4 * (k & 1))) & 15;
            if (pc[k] % 6 == KING) king[pc[k] >= 6] = sq[k];
            k++;
        }
        for (int s = 0; s < 2; s++) {
            int c = s ? !x->stm : x->stm, mir = (king[c] & 7) >= 4 ? 7 : 0;
            int32_t *o = (s ? them : us) + 32 * i;
            for (int m = 0; m < 32; m++) o[m] = m < k ? feature(c, mir, pc[m], sq[m]) : 768;
        }
        bucket[i] = (k - 1) / 4;
        score[i] = x->stm ? -x->score : x->score;
        result[i] = (x->stm ? 2 - x->result : x->result) / 2.0f;
    }
}

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", "Search core, used through ctypes.", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
