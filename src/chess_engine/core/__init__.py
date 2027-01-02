"""Python side of the C search core."""
import ctypes as c
import importlib.util
from pathlib import Path

_spec = importlib.util.find_spec("chess_engine._core")
if _spec is None:
    raise ImportError("the C core is not built; run: pip install -e .")
lib = c.CDLL(_spec.origin)

INFO = c.CFUNCTYPE(None, c.c_int, c.c_int, c.c_int, c.c_uint64, c.c_double, c.c_char_p)
_SIGNATURES = {
    "core_init": (None, []),
    "net_bytes": (c.c_int, []),
    "net_hidden": (c.c_int, []),
    "core_perft": (c.c_uint64, [c.c_char_p, c.c_int]),
    "core_eval": (c.c_int, [c.c_char_p, c.c_char_p]),
    "core_selftest": (c.c_int, [c.c_char_p, c.c_int, c.c_uint64]),
    "engine_new": (c.c_void_p, [c.c_int, c.c_int, c.c_char_p]),
    "engine_free": (None, [c.c_void_p]),
    "engine_new_game": (None, [c.c_void_p]),
    "engine_set_off": (None, [c.c_void_p, c.c_uint]),
    "engine_stop": (None, [c.c_void_p]),
    "engine_search": (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p, c.c_double, c.c_double, c.c_uint64, c.c_int, INFO,
                                c.c_char_p, c.POINTER(c.c_int), c.POINTER(c.c_int), c.POINTER(c.c_uint64)]),
    "core_selfplay": (c.c_long, [c.c_char_p, c.c_char_p, c.c_int, c.c_uint64, c.c_int, c.c_uint64]),
    "param_count": (c.c_int, []),
    "param_info": (c.c_char_p, [c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_int), c.POINTER(c.c_int)]),
    "core_match": (None, [c.c_char_p, c.c_uint, c.c_void_p, c.c_char_p, c.c_uint, c.c_void_p, c.c_int, c.c_uint64, c.c_double, c.c_int,
                          c.c_uint64, c.POINTER(c.c_int), c.POINTER(c.c_int)]),
    "core_batch": (None, [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]),
}
for _name, (_result, _args) in _SIGNATURES.items():
    _function = getattr(lib, _name)
    _function.restype, _function.argtypes = _result, _args
lib.core_init()

NET_PATH = Path(__file__).with_name("net.bin")

# Switches for ablation matches, see core/search.h
OFF = {name: 1 << i for i, name in enumerate((
    "null", "lmr", "singular", "corrhist", "rfp", "lmp", "see", "futility", "conthist", "net", "probcut"))}


def load_net(path=NET_PATH):
    """Network file as bytes, or None for the hand-set evaluation."""
    if path is None:
        return None
    data = Path(path).read_bytes()
    if len(data) != lib.net_bytes():
        raise ValueError(f"{path} does not fit this build ({len(data)} instead of {lib.net_bytes()} bytes)")
    return data


def params():
    """Tunable search numbers: {name: (value, minimum, maximum)}."""
    found = {}
    for i in range(lib.param_count()):
        value, low, high = c.c_int(), c.c_int(), c.c_int()
        name = lib.param_info(i, value, low, high).decode()
        found[name] = (value.value, low.value, high.value)
    return found


def _param_array(changes):
    if not changes:
        return None
    info = params()
    values = {name: value for name, (value, _, _) in info.items()}
    unknown = changes.keys() - values.keys()
    if unknown:
        raise KeyError(f"unknown parameters: {sorted(unknown)}")
    for name, value in changes.items():
        if not info[name][1] <= round(value) <= info[name][2]:
            raise ValueError(f"{name}={value} is outside {info[name][1:]}")
    values.update(changes)
    return (c.c_int * len(values))(*(round(v) for v in values.values()))


def match(net0, net1, games, *, nodes=0, movetime=0.0, off0=0, off1=0, params0=None, params1=None, threads=8, seed=1):
    """Play side 0 against side 1 and return ((wins, draws, losses), results of the game pairs).

    params0 and params1 override search numbers, e.g. {"rfp_margin": 60}.
    """
    wdl, pairs = (c.c_int * 3)(), (c.c_int * 5)()
    lib.core_match(net0, off0, _param_array(params0), net1, off1, _param_array(params1), games, nodes, movetime,
                   threads, seed, wdl, pairs)
    return tuple(wdl), tuple(pairs)
