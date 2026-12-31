"""Play against the engine in the terminal."""
import argparse

import chess

from chess_engine.engine import Engine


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
    parser.add_argument("--seconds", type=float, default=1.0, help="thinking time per engine move")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="position to start from")
    args = parser.parse_args()

    board = chess.Board(args.fen)
    human = chess.WHITE if args.colour == "white" else chess.BLACK

    def show():
        print(f"\n{board.unicode(orientation=human, empty_square='.')}\n")

    with Engine(threads=args.threads) as engine:
        while not board.is_game_over(claim_draw=True):
            if board.turn == human:
                show()
                move = ask_move(board)
                if move is None:
                    return
            else:
                result = engine.search(board, maximum=args.seconds)
                move = result.move
                print(f"engine: {board.san(move)}  ({result.score / 100:+.2f}, depth {result.depth})")
            board.push(move)
    show()
    print(board.result(claim_draw=True))


if __name__ == "__main__":
    main()
