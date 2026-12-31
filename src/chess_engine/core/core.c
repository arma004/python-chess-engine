/* Library interface: network evaluation and search. */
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
        t->id = i; t->net = e->net; t->tt = &e->tt; t->params = DEFAULT_PARAMS; t->stop = &e->stop; t->start = start;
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

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", "Search core, used through ctypes.", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
