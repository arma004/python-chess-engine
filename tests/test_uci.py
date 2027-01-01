"""Conversation with the engine over the UCI protocol."""
import queue
import subprocess
import sys
import threading

import pytest


@pytest.fixture
def uci():
    process = subprocess.Popen([sys.executable, "-m", "chess_engine.uci"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, bufsize=1)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(line.strip()) for line in process.stdout], daemon=True).start()

    def talk(*commands, until):
        for command in commands:
            process.stdin.write(command + "\n")
        seen = []
        while not seen or not seen[-1].startswith(until):
            seen.append(lines.get(timeout=20))
        return seen

    yield talk
    process.stdin.close()
    assert process.wait(timeout=10) == 0


def test_game_commands(uci):
    assert any(line.startswith("id name") for line in uci("uci", until="uciok"))
    uci("setoption name Hash value 16", "setoption name Threads value 2", "isready", until="readyok")
    answer = uci("position startpos moves e2e4 e7e5", "go wtime 1000 btime 1000 winc 10 binc 10", until="bestmove")
    assert answer[-1] != "bestmove 0000" and any("score" in line for line in answer)
    assert uci("position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "go depth 6", until="bestmove")[-1] == "bestmove a1a8"


def test_stop_ends_an_infinite_search(uci):
    uci("position startpos", "go infinite", until="info depth 8")
    assert uci("stop", until="bestmove")[-1] != "bestmove 0000"


def test_no_legal_move(uci):
    assert uci("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "go depth 3", until="bestmove")[-1] == "bestmove 0000"
