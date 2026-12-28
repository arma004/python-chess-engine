"""Let two agent files play each other, colours swapped after every game.

Every file with an ``act(observation)`` function can take part: the engine itself, an older
version from ``versions/`` or a variant from ``variants/``. Each player has one clock for the
whole game; running out of time or answering with an illegal move loses.
"""
import argparse
import importlib.util
import itertools
import random
import time
from pathlib import Path

import chess

ENGINE = Path(__file__).with_name("engine.py")
CLOCK_S = 5.0
_ids = itertools.count()


def load_agent(path):
    """Import an agent file as a fresh module, so no state survives from an earlier game."""
    spec = importlib.util.spec_from_file_location(f"agent_{next(_ids)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observe(board, clock):
    """What an agent gets to see before it moves."""
    return {
        "fen": board.fen(),
        "history": [move.uci() for move in board.move_stack],
        "legal_moves": [move.uci() for move in board.legal_moves],
        "ply": board.ply(),
        "time_remaining_s": clock[board.turn],
        "opponent_time_remaining_s": clock[not board.turn],
    }


def random_opening(plies, seed):
    """A game that starts with random moves, so repeated matches do not repeat the same game."""
    rng = random.Random(seed)
    while True:
        board = chess.Board()
        while board.ply() < plies and not board.is_game_over():
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            return board


def play_game(white, black, clock_s=CLOCK_S, board=None):
    """Play one game and return (result, reason, board); result is "1-0", "0-1" or "1/2-1/2"."""
    board = board or chess.Board()
    players = {chess.WHITE: white, chess.BLACK: black}
    clock = {chess.WHITE: clock_s, chess.BLACK: clock_s}
    while (outcome := board.outcome(claim_draw=True)) is None:
        side = board.turn
        observation = observe(board, clock)
        start = time.perf_counter()
        move = players[side].act(observation)["move"]
        clock[side] -= time.perf_counter() - start
        loss = "0-1" if side == chess.WHITE else "1-0"
        if clock[side] <= 0:
            return loss, "time", board
        if move not in observation["legal_moves"]:
            return loss, "illegal move", board
        board.push_uci(move)
    return outcome.result(), outcome.termination.name.lower().replace("_", " "), board


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("opponent", type=Path, help="agent file to play against")
    parser.add_argument("--agent", type=Path, default=ENGINE, help="agent file to test (default: the engine)")
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--clock", type=float, default=CLOCK_S, help="seconds per player and game")
    parser.add_argument("--random-plies", type=int, default=0,
                        help="start every pair of games with this many random moves")
    args = parser.parse_args()

    points = 0.0
    for number in range(args.games):
        agent, opponent = load_agent(args.agent), load_agent(args.opponent)
        as_white = number % 2 == 0
        pair = (agent, opponent) if as_white else (opponent, agent)
        result, reason, board = play_game(*pair, clock_s=args.clock,
                                          board=random_opening(args.random_plies, number // 2))
        score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == as_white)
        points += score
        colour = "white" if as_white else "black"
        print(f"game {number + 1}: {args.agent.stem} as {colour}, {result} ({reason}, {board.ply()} plies)")
    print(f"{args.agent.stem} {points:g} : {args.games - points:g} {args.opponent.stem}")


if __name__ == "__main__":
    main()
