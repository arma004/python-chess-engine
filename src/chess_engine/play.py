"""Play against the engine in the terminal."""
import argparse

import chess

from chess_engine.match import CLOCK_S, ENGINE, load_agent, observe


def ask_move(board):
    """Read a move in SAN (Nf3) or UCI (g1f3) notation; None means the player resigns."""
    while True:
        text = input("your move: ").strip()
        if text in ("quit", "resign"):
            return None
        for parse in (board.parse_san, board.parse_uci):
            try:
                return parse(text)
            except ValueError:
                pass
        print("not a legal move, try e.g. Nf3 or g1f3 (quit to stop)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colour", choices=("white", "black"), default="white", help="your colour")
    parser.add_argument("--clock", type=float, default=CLOCK_S,
                        help="thinking time assumed for every engine move, as if this much were left for the game")
    args = parser.parse_args()

    board = chess.Board()
    engine = load_agent(ENGINE)
    human = chess.WHITE if args.colour == "white" else chess.BLACK
    clock = {chess.WHITE: args.clock, chess.BLACK: args.clock}
    while not board.is_game_over(claim_draw=True):
        if board.turn == human:
            print(f"\n{board.unicode(orientation=human, empty_square='.')}\n")
            move = ask_move(board)
            if move is None:
                return
        else:
            move = chess.Move.from_uci(engine.act(observe(board, clock))["move"])
            print(f"engine: {board.san(move)}")
        board.push(move)
    print(f"\n{board.unicode(orientation=human, empty_square='.')}\n\n{board.result(claim_draw=True)}")


if __name__ == "__main__":
    main()
