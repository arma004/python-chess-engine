"""How much is each search technique worth? Plays the full engine against itself with one technique off."""
import argparse
import time

from chess_engine.core import NET_PATH, OFF, load_net, match
from elo import elo

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--nodes", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hand", action="store_true", help="use the hand-set evaluation")
    parser.add_argument("names", nargs="*", default=[name for name in OFF if name != "net"])
    args = parser.parse_args()
    net = None if args.hand else load_net(NET_PATH)
    for name in args.names:
        start = time.time()
        wdl, pairs = match(net, net, args.games, nodes=args.nodes, off1=OFF[name], threads=args.threads, seed=11)
        gain, error = elo(pairs)
        print(f"{name:9} {gain:+7.1f} ± {error:4.1f} Elo  W/D/L {wdl}  {time.time() - start:.0f} s", flush=True)
