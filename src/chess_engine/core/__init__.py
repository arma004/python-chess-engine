"""Python side of the C core."""
import ctypes as c
import importlib.util
from pathlib import Path

_spec = importlib.util.find_spec("chess_engine._core")
if _spec is None:
    raise ImportError("the C core is not built; run: pip install -e .")
lib = c.CDLL(_spec.origin)

_SIGNATURES = {
    "core_init": (None, []),
    "net_bytes": (c.c_int, []),
    "core_perft": (c.c_uint64, [c.c_char_p, c.c_int]),
    "core_eval": (c.c_int, [c.c_char_p, c.c_char_p]),
    "core_selftest": (c.c_int, [c.c_char_p, c.c_int, c.c_uint64]),
}
for _name, (_result, _args) in _SIGNATURES.items():
    _function = getattr(lib, _name)
    _function.restype, _function.argtypes = _result, _args
lib.core_init()

NET_PATH = Path(__file__).with_name("net.bin")


def load_net(path=NET_PATH):
    """Network file as bytes, or None for the hand-set evaluation."""
    if path is None:
        return None
    data = Path(path).read_bytes()
    if len(data) != lib.net_bytes():
        raise ValueError(f"{path} does not fit this build ({len(data)} instead of {lib.net_bytes()} bytes)")
    return data
