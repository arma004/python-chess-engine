/* Library interface of the C core. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "board.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static pthread_once_t once = PTHREAD_ONCE_INIT;
API void core_init(void) { pthread_once(&once, init_board); }

API U64 core_perft(const char *fen, int depth) {
    Pos p;
    return parse_fen(&p, fen) ? perft(&p, depth) : 0;
}

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", "C core, used through ctypes.", -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
