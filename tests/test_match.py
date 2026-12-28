"""Full games on the clock against an earlier version."""
from pathlib import Path

import pytest

from chess_engine.match import ENGINE, load_agent, play_game

EARLIER = Path(__file__).parents[1] / "versions" / "chess_agent_v16.py"


@pytest.mark.parametrize("engine_is_white", [True, False])
def test_game_ends_without_incident(engine_is_white):
    engine, earlier = load_agent(ENGINE), load_agent(EARLIER)
    players = (engine, earlier) if engine_is_white else (earlier, engine)
    _, reason, board = play_game(*players)
    assert reason not in ("time", "illegal move")
    assert board.is_game_over(claim_draw=True)
