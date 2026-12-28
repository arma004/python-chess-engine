"""The browser board: what the page asks for, over a real connection."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import play_match


@pytest.fixture(scope="module")
def ask():
    play_match.Handler.match = play_match.Match()
    server = ThreadingHTTPServer(("127.0.0.1", 0), play_match.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", data, timeout=30) as answer:
            return answer.read().decode()

    yield request
    server.shutdown()
    server.server_close()


def test_page_and_pieces(ask):
    assert "<title>Chess match</title>" in ask("/")
    assert all("<svg" in ask(f"/piece/{colour}{kind}.svg") for colour in "wb" for kind in "pnbrqk")
    assert {"Engine", "Version 1", "Variant A"} <= set(json.loads(ask("/players")))


def test_state_knows_the_rules(ask):
    state = json.loads(ask("/state", {"moves": ["f2f3", "e7e5", "g2g4", "d8h4"]}))
    assert (state["result"], state["reason"], state["check"]) == ("0-1", "checkmate", "e1")
    assert state["san"][-1] == "Qh4#" and state["legal"] == []


@pytest.mark.parametrize("player", ["Engine", "Version 1"])
def test_agents_answer_with_legal_moves(ask, player):
    moves = ["e2e4"]
    for _ in range(3):
        answer = json.loads(ask("/think", {"game": "1", "moves": moves, "player": player, "seconds": 0.1}))
        assert answer["move"] in json.loads(ask("/state", {"moves": moves}))["legal"]
        moves.append(answer["move"])


@pytest.mark.parametrize("body", [{"moves": ["e2e5"]}, {"nonsense": 1}])
def test_bad_requests_are_refused(ask, body):
    with pytest.raises(urllib.error.HTTPError) as error:
        ask("/state", body)
    assert error.value.code == 400
