"""Full games on the clock against the first version."""
from pathlib import Path

import pytest

from chess_engine.match import ENGINE, load_agent, play_game

BASELINE = Path(__file__).parents[1] / "versions" / "chess_agent_v1.py"


@pytest.mark.parametrize("engine_is_white", [True, False])
def test_game_ends_without_incident(engine_is_white):
    engine, baseline = load_agent(ENGINE), load_agent(BASELINE)
    players = (engine, baseline) if engine_is_white else (baseline, engine)
    _, reason, board = play_game(*players)
    assert reason not in ("time", "illegal move")
    assert board.is_game_over(claim_draw=True)
