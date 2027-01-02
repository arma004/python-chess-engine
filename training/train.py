"""Train the evaluation network on self-play positions.

The target mixes the search score (a lookahead value, as in TD learning) with the final result of the
game (a Monte Carlo return). Both are win probabilities; --result is the weight of the game result.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from chess_engine.core import lib

HIDDEN, BUCKETS = lib.net_hidden(), 8
QA, QB, SCALE = 255, 64, 400


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ft = torch.nn.Parameter(torch.empty(768, HIDDEN).uniform_(-0.05, 0.05))
        self.ft_bias = torch.nn.Parameter(torch.zeros(HIDDEN))
        self.out = torch.nn.Parameter(torch.empty(BUCKETS, 2 * HIDDEN).uniform_(-0.05, 0.05))
        self.out_bias = torch.nn.Parameter(torch.zeros(BUCKETS))

    def accumulate(self, index):
        dense = torch.zeros(len(index), 769, device=index.device).scatter_(1, index, 1.0)
        return torch.clamp(dense[:, :768] @ self.ft + self.ft_bias, 0, 1) ** 2

    def forward(self, us, them, bucket):
        hidden = torch.cat([self.accumulate(us), self.accumulate(them)], 1)
        return (hidden * self.out[bucket]).sum(1) + self.out_bias[bucket]

    def clip(self):
        with torch.no_grad():
            self.ft.clamp_(-1.98, 1.98)
            self.out.clamp_(-127 / QB, 127 / QB)

    def quantised(self):
        """Bytes in the layout of the Net struct in core/nnue.h."""
        def ints(tensor, scale, kind):
            return np.round(tensor.detach().cpu().numpy().astype(np.float64) * scale).astype(kind).tobytes()
        return (ints(self.ft, QA, np.int16) + ints(self.ft_bias, QA, np.int16)
                + ints(self.out, QB, np.int16) + ints(self.out_bias, QA * QB, np.int32))


def batch(data, index, device):
    """Decode records into feature indices, bucket, score and result for the side to move."""
    n = len(index)
    index = np.sort(index).astype(np.int64)
    records = np.ascontiguousarray(data[index])
    us, them = np.empty((n, 32), np.int32), np.empty((n, 32), np.int32)
    bucket, score, result = np.empty(n, np.int64), np.empty(n, np.float32), np.empty(n, np.float32)
    lib.core_batch(records.ctypes.data, None, n, *(a.ctypes.data for a in (us, them, bucket, score, result)))
    return (*(torch.from_numpy(a).to(device) for a in (us.astype(np.int64), them.astype(np.int64), bucket)),
            torch.from_numpy(score).to(device), torch.from_numpy(result).to(device))


def loss_of(net, data, index, device, weight):
    us, them, bucket, score, result = batch(data, index, device)
    target = (1 - weight) * torch.sigmoid(score / SCALE) + weight * result
    return (torch.abs(torch.sigmoid(net(us, them, bucket)) - target) ** 2.5).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=Path, help="checkpoint (.pt) to continue from")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--result", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    files = [np.fromfile(path, np.uint8, count=path.stat().st_size // 32 * 32).reshape(-1, 32) for path in args.data]
    # hold out the end of every file, so training and validation never share a game
    held = [len(f) // 50 for f in files]
    train = np.concatenate([f[:-h] for f, h in zip(files, held)])
    valid = np.concatenate([f[-h:] for f, h in zip(files, held)])
    del files
    print(f"{len(train):,} training and {len(valid):,} validation positions, hidden {HIDDEN}, {device}", flush=True)

    net = Net().to(device)
    if args.start:
        net.load_state_dict(torch.load(args.start, map_location=device))
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1, (s + 1) / 200) * (0.01 + 0.99 * (1 + math.cos(math.pi * s / args.steps)) / 2))
    order, at, total, start = rng.permutation(len(train)), 0, 0.0, time.time()
    for step in range(1, args.steps + 1):
        if at + args.batch > len(order):
            order, at = rng.permutation(len(train)), 0
        loss = loss_of(net, train, order[at:at + args.batch], device, args.result)
        at += args.batch
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        net.clip()
        total += loss.detach()
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                picks = np.array_split(np.arange(len(valid)), max(1, len(valid) // args.batch))
                check = sum(loss_of(net, valid, p, device, args.result).item() for p in picks) / len(picks)
            print(f"step {step}: training {float(total) / 1000:.6f}, validation {check:.6f}, {time.time() - start:.0f} s", flush=True)
            total = 0.0
            torch.save(net.state_dict(), args.out.with_suffix(".pt"))
            args.out.write_bytes(net.quantised())
    # the quantised network in C must agree with the one trained here
    import chess
    from chess_engine.core import load_net
    raw = load_net(args.out)
    for fen in (chess.STARTING_FEN, "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"):
        print(f"{lib.core_eval(raw, fen.encode()):+5d}  {fen}")


if __name__ == "__main__":
    main()
