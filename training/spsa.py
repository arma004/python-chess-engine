"""Tune all search numbers at once with SPSA (simultaneous perturbation stochastic approximation).

Every step shifts all parameters randomly up or down, lets the two opposite shifts play each other, and
moves the parameters a little towards the winner.
"""
import argparse
import json
import random
import time
from pathlib import Path

from chess_engine.core import NET_PATH, load_net, match, params

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="JSON file with the state, continued if it exists")
    parser.add_argument("--net", type=Path, default=NET_PATH)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--games", type=int, default=32, help="games per step")
    parser.add_argument("--nodes", type=int, default=6000)
    parser.add_argument("--rate", type=float, default=0.25, help="step size in units of the perturbation per net point fraction")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    net, info = load_net(args.net), params()
    state = json.loads(args.out.read_text()) if args.out.exists() else {
        "step": 0, "values": {name: float(value) for name, (value, _, _) in info.items()}}
    values, start = state["values"], time.time()
    while state["step"] < args.steps:
        k = state["step"]
        rng = random.Random(k)
        size = {name: max((high - low) / 12 / (1 + k) ** 0.101, 0.5) for name, (_, low, high) in info.items()}
        sign = {name: rng.choice((-1, 1)) for name in info}

        def shifted(way):
            # random rounding, so that parameters with a small range move too
            return {name: min(max(int(values[name] + way * sign[name] * size[name] + rng.random()), info[name][1]),
                              info[name][2]) for name in info}
        (win, _, loss), _ = match(net, net, args.games, nodes=args.nodes, params0=shifted(1), params1=shifted(-1),
                                  threads=args.threads, seed=100_000 + k)
        gain = args.rate * (win - loss) / args.games * (1 + args.steps * 0.1) ** 0.602 / (1 + args.steps * 0.1 + k) ** 0.602 * 4
        for name, (_, low, high) in info.items():
            values[name] = min(max(values[name] + gain * sign[name] * size[name], low), high)
        state["step"] = k + 1
        if state["step"] % 25 == 0:
            args.out.write_text(json.dumps(state, indent=1))
            print(state["step"], f"{time.time() - start:.0f} s", {n: round(v) for n, v in values.items()}, flush=True)
    args.out.write_text(json.dumps(state, indent=1))
