"""UCI protocol, so the engine works in chess GUIs and with lichess-bot."""
import sys
import threading

import chess

from chess_engine.engine import Engine, time_limits


def send(text):
    print(text, flush=True)


class Uci:
    def __init__(self):
        self.hash_mb, self.threads = 64, 1
        self.engine = None
        self.board = chess.Board()
        self.worker = None
        self.release = threading.Event()  # set once an infinite search may answer

    def ready(self):
        if self.engine is None:
            self.engine = Engine(self.hash_mb, self.threads)

    def finish(self):
        """Stop a running search and wait for its answer."""
        self.release.set()
        while self.worker and self.worker.is_alive():
            self.engine.stop()
            self.worker.join(0.005)
        self.worker = None

    def set_option(self, words):
        name = " ".join(words[1:words.index("value")]).lower() if "value" in words else ""
        value = words[-1]
        if name == "hash":
            self.hash_mb = min(max(int(value), 1), 65536)
        elif name == "threads":
            self.threads = min(max(int(value), 1), 256)
        else:
            return
        if self.engine:
            self.engine.configure(self.hash_mb, self.threads)

    def set_position(self, words):
        moves = words.index("moves") if "moves" in words else len(words)
        board = chess.Board() if words[0] == "startpos" else chess.Board(" ".join(words[1:moves]))
        for move in words[moves + 1:]:
            board.push_uci(move)
        self.board = board

    def go(self, words):
        given = {name: int(words[i + 1]) for i, name in enumerate(words[:-1]) if words[i + 1].lstrip("-").isdigit()}
        limits = {}
        if "movetime" in given:
            limits["maximum"] = max(given["movetime"] - 10, 1) / 1000
        own, increment = ("wtime", "winc") if self.board.turn else ("btime", "binc")
        if own in given:
            limits["planned"], limits["maximum"] = time_limits(
                given[own] / 1000, given.get(increment, 0) / 1000, given.get("movestogo"))
        limits.update({name: given[name] for name in ("nodes", "depth") if name in given})
        self.release.clear()
        if "infinite" not in words:
            self.release.set()
        self.worker = threading.Thread(target=self.think, args=(self.board.copy(), limits), daemon=True)
        self.worker.start()

    def think(self, board, limits):
        def report(info):
            score = f"cp {info.score}" if info.mate is None else f"mate {info.mate}"
            send(f"info depth {info.depth} seldepth {info.seldepth} score {score} nodes {info.nodes} "
                 f"nps {int(info.nodes / max(info.seconds, 1e-6))} time {int(info.seconds * 1000)} pv {' '.join(info.pv)}")
        try:
            move = self.engine.search(board, on_info=report, **limits).move.uci()
        except ValueError:
            move = "0000"
        self.release.wait()
        send(f"bestmove {move}")

    def run(self, lines):
        for line in lines:
            words = line.split()
            if not words:
                continue
            command, rest = words[0], words[1:]
            if command == "uci":
                send("id name python-chess-engine 1.0\nid author Arne Maier")
                send("option name Hash type spin default 64 min 1 max 65536")
                send("option name Threads type spin default 1 min 1 max 256")
                send("uciok")
            elif command == "isready":
                self.ready()
                send("readyok")
            elif command == "stop":
                self.finish()
            elif command == "quit":
                break
            elif command in ("ucinewgame", "setoption", "position", "go"):
                self.finish()
                self.ready()
                try:
                    if command == "ucinewgame":
                        self.engine.new_game()
                    elif command == "setoption":
                        self.set_option(rest)
                    elif command == "position":
                        self.set_position(rest)
                    else:
                        self.go(rest)
                except (ValueError, IndexError) as error:
                    send(f"info string ignored: {error}")
        self.finish()


def main():
    Uci().run(sys.stdin)


if __name__ == "__main__":
    main()
