"""Unit tests for the Elo rating system."""

import numpy as np
import pandas as pd
import pytest

from src.elo import EloSystem, build_elo_features


def test_elo_system_basic():
    elo = EloSystem(k=32, initial=1500)
    assert elo.get(1) == 1500.0
    assert elo.predict(1, 2) == pytest.approx(0.5)

    # After team 1 beats team 2, team 1's rating rises
    elo.update(1, 2, winner_id=1)
    assert elo.get(1) > 1500.0
    assert elo.get(2) < 1500.0
    # Zero-sum: total preserved
    assert elo.get(1) + elo.get(2) == pytest.approx(3000.0)


def test_elo_system_repeated_wins():
    elo = EloSystem(k=32, initial=1500)
    for _ in range(10):
        elo.update(1, 2, winner_id=1)
    # After 10 consecutive wins, team 1 should be well above 1500
    assert elo.get(1) > 1600
    assert elo.get(2) < 1400
    # Predicted prob should strongly favour team 1
    assert elo.predict(1, 2) > 0.75


def test_build_elo_features_causal():
    df = pd.DataFrame([
        {"match id": 1, "team1": "A", "team2": "B", "team1_id": 1, "team2_id": 2,
         "winner": "A", "winner_id": 1, "toss winner": "A", "toss decision": "bat",
         "match_dt": "2022-01-01", "ground_id": 10,
         "inning1_runs": 150, "inning2_runs": 140,
         "inning1_balls": 120, "inning2_balls": 120},
        {"match id": 2, "team1": "A", "team2": "B", "team1_id": 1, "team2_id": 2,
         "winner": "A", "winner_id": 1, "toss winner": "B", "toss decision": "bat",
         "match_dt": "2022-01-05", "ground_id": 10,
         "inning1_runs": 160, "inning2_runs": 170,
         "inning1_balls": 120, "inning2_balls": 120},
    ])
    result = build_elo_features(df, k=32)

    # First match: both start at 1500
    assert result.iloc[0]["elo_team1"] == 1500.0
    assert result.iloc[0]["elo_team2"] == 1500.0
    assert result.iloc[0]["elo_win_prob_team1"] == pytest.approx(0.5)

    # Second match: team 1 won match 1 → higher rating
    assert result.iloc[1]["elo_team1"] > 1500.0
    assert result.iloc[1]["elo_team2"] < 1500.0
    assert result.iloc[1]["elo_win_prob_team1"] > 0.5
