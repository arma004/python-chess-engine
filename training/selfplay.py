"""Let the engine play itself and store quiet positions with search score and game result."""
import argparse
import time
from pathlib import Path

from chess_engine.core import lib, load_net

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="record file, new games are appended")
    parser.add_argument("--net", type=Path, help="network that plays (default: hand-set evaluation)")
    parser.add_argument("--positions", type=float, default=4e6, help="stop once the file holds this many")
    parser.add_argument("--nodes", type=int, default=5000, help="search effort per move")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    net = load_net(args.net)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start, first = time.time(), None
    while True:
        size = args.out.stat().st_size // 32 if args.out.exists() else 0
        first = size if first is None else first
        rate = (size - first) / (time.time() - start + 1e-9)
        print(f"{size:,} positions, {rate:,.0f}/s", flush=True)
        if size >= args.positions:
            break
        # the size makes a new seed for every chunk, also after a restart
        lib.core_selfplay(net, str(args.out).encode(), 1000, args.nodes, args.threads, size + 1)
