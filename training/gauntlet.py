"""Rating estimate: games against Stockfish limited to a given UCI_Elo, both on the same clock."""
import argparse
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

from chess_engine.engine import Engine, time_limits


def opening(seed):
    """Six random plies that leave the position roughly level."""
    rng = random.Random(seed)
    with Engine(hash_mb=8) as referee:
        while True:
            board = chess.Board()
            for _ in range(6):
                board.push(rng.choice(list(board.legal_moves)))
                if board.is_game_over():
                    break
            else:
                if abs(referee.search(board, nodes=50_000).score) < 80:
                    return board


def play(job):
    seed, white, args = job
    board = opening(seed)
    clock = {chess.WHITE: args.clock, chess.BLACK: args.clock}
    with Engine(hash_mb=32) as engine, chess.engine.SimpleEngine.popen_uci(args.stockfish) as rival:
        options = {"Threads": 1, "Hash": 32}
        if args.elo:
            options |= {"UCI_LimitStrength": True, "UCI_Elo": args.elo}
        rival.configure(options)
        while (outcome := board.outcome(claim_draw=True)) is None:
            side, start = board.turn, time.perf_counter()
            if side == white:
                planned, maximum = time_limits(clock[side], args.increment)
                move = engine.search(board, planned=planned, maximum=maximum).move
            else:
                move = rival.play(board, chess.engine.Limit(
                    white_clock=clock[True], black_clock=clock[False],
                    white_inc=args.increment, black_inc=args.increment)).move
            clock[side] -= time.perf_counter() - start
            if clock[side] <= 0:
                return (0.0 if side == white else 1.0), "time", side == white
            clock[side] += args.increment
            board.push(move)
    score = 0.5 if outcome.winner is None else float(outcome.winner == white)
    return score, outcome.termination.name.lower(), False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elo", type=int, help="Stockfish UCI_Elo (1320 to 3190); full strength if left out")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--clock", type=float, default=10)
    parser.add_argument("--increment", type=float, default=0.1)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--stockfish", default="stockfish")
    args = parser.parse_args()
    jobs = [(seed // 2, seed % 2 == 0, args) for seed in range(args.games)]
    with ThreadPoolExecutor(args.parallel) as pool:
        results = list(pool.map(play, jobs))
    points = [score for score, _, _ in results]
    mean = sum(points) / len(points)
    error = 1.96 * math.sqrt(sum((p - mean) ** 2 for p in points) / len(points) ** 2)
    ours = sum(1 for _, reason, mine in results if reason == "time" and mine)
    theirs = sum(1 for _, reason, mine in results if reason == "time" and not mine)
    line = f"Stockfish {args.elo or 'full'}: {points.count(1.0)} wins, {points.count(0.5)} draws, {points.count(0.0)} losses"
    line += f", score {mean:.3f} ± {error:.3f}, lost on time: we {ours}, Stockfish {theirs}"
    if args.elo and 0 < mean < 1:
        line += f", rating about {args.elo - 400 * math.log10(1 / mean - 1):.0f}"
    print(line)


if __name__ == "__main__":
    main()
