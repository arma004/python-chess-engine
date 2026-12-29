"""Python side of the C core."""
import ctypes as c
import importlib.util

_spec = importlib.util.find_spec("chess_engine._core")
if _spec is None:
    raise ImportError("the C core is not built; run: pip install -e .")
lib = c.CDLL(_spec.origin)

_SIGNATURES = {
    "core_init": (None, []),
    "core_perft": (c.c_uint64, [c.c_char_p, c.c_int]),
}
for _name, (_result, _args) in _SIGNATURES.items():
    _function = getattr(lib, _name)
    _function.restype, _function.argtypes = _result, _args
lib.core_init()
