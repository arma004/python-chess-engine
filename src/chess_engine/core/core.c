/* Library interface of the C core. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "nnue.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static pthread_once_t once = PTHREAD_ONCE_INIT;
API void core_init(void) { pthread_once(&once, init_board); }
API int net_bytes(void) { return sizeof(Net); }

API U64 core_perft(const char *fen, int depth) {
    Pos p;
    return parse_fen(&p, fen) ? perft(&p, depth) : 0;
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

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", "C core, used through ctypes.", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
