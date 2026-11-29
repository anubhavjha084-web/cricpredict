"""Unit tests verifying bug fixes and zero temporal leakage in feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.features import HistoricalLookup, build_feature_table


def _make_sample_tables():
    df_match = pd.DataFrame([
        {
            "match id": 1,
            "team1": "TeamA",
            "team2": "TeamB",
            "winner": "TeamB",
            "winner_id": 200,
            "toss winner": "TeamA",
            "toss decision": "bat",
            "match_dt": "2022-01-01",
            "season": "2022",
            "ground_id": 10,
            "inning1_runs": 150,
            "inning1_balls": 120,
            "inning2_runs": 152,
            "inning2_balls": 100,
            "team1_id": 100,
            "team2_id": 200,
            "team1_roster_ids": "1.0:2.0",
            "team2_roster_ids": "3.0:4.0",
        },
        {
            "match id": 2,
            "team1": "TeamB",
            "team2": "TeamA",
            "winner": "TeamA",
            "winner_id": 100,
            "toss winner": "TeamB",
            "toss decision": "bat",
            "match_dt": "2022-01-05",
            "season": "2022",
            "ground_id": 20,
            "inning1_runs": 180,
            "inning1_balls": 120,
            "inning2_runs": 181,
            "inning2_balls": 90,
            "team1_id": 200,
            "team2_id": 100,
            "team1_roster_ids": "3.0:4.0",
            "team2_roster_ids": "1.0:2.0",
        },
        # Future match after query date 2022-01-10 (must NEVER be used!)
        {
            "match id": 3,
            "team1": "TeamA",
            "team2": "TeamB",
            "winner": "TeamA",
            "winner_id": 100,
            "toss winner": "TeamA",
            "toss decision": "bat",
            "match_dt": "2022-01-20",
            "season": "2022",
            "ground_id": 10,
            "inning1_runs": 250,
            "inning1_balls": 120,
            "inning2_runs": 100,
            "inning2_balls": 120,
            "team1_id": 100,
            "team2_id": 200,
            "team1_roster_ids": "1.0:2.0",
            "team2_roster_ids": "3.0:4.0",
        },
    ])

    df_bat = pd.DataFrame([
        {"match id": 1, "batsman_id": 1.0, "runs": 60, "balls_faced": 30, "match_dt": "2022-01-01"},
        {"match id": 2, "batsman_id": 1.0, "runs": 40, "balls_faced": 20, "match_dt": "2022-01-05"},
        {"match id": 3, "batsman_id": 1.0, "runs": 99, "balls_faced": 30, "match_dt": "2022-01-20"},
    ])

    df_bowl = pd.DataFrame([
        {"match id": 1, "bowler_id": 3.0, "runs": 24, "wicket_count": 3, "balls_bowled": 24, "economy": 6.0, "match_dt": "2022-01-01"},
        {"match id": 2, "bowler_id": 3.0, "runs": 40, "wicket_count": 1, "balls_bowled": 24, "economy": 10.0, "match_dt": "2022-01-05"},
        {"match id": 3, "bowler_id": 3.0, "runs": 10, "wicket_count": 5, "balls_bowled": 24, "economy": 2.5, "match_dt": "2022-01-20"},
    ])
    return df_match, df_bat, df_bowl


def test_team_avg_runs_and_strike_rate_handle_team2_correctly():
    df_match, df_bat, df_bowl = _make_sample_tables()
    lookup = HistoricalLookup.from_dataframes(df_match, df_bat, df_bowl)
    dt = pd.Timestamp("2022-01-10")

    # TeamA batted 1st in match 1 (150 runs / 120 balls = SR 125.0)
    # and batted 2nd as team2 in match 2 (181 runs / 90 balls = SR 201.111...)
    avg_runs_a = lookup.team_avg_runs_last_n(100, dt, 15)
    assert avg_runs_a == pytest.approx((150.0 + 181.0) / 2.0)

    avg_sr_a = lookup.team_avg_strike_rate_last_n(100, dt, 15)
    expected_sr_a = ((150.0 / 120.0) * 100.0 + (181.0 / 90.0) * 100.0) / 2.0
    assert avg_sr_a == pytest.approx(expected_sr_a)
    assert avg_sr_a != pytest.approx(avg_runs_a)


def test_avg_wickets_last_n_differs_from_avg_economy_last_n():
    df_match, df_bat, df_bowl = _make_sample_tables()
    lookup = HistoricalLookup.from_dataframes(df_match, df_bat, df_bowl)
    dt = pd.Timestamp("2022-01-10")

    wkts = lookup.avg_wickets_last_n("3.0:4.0", dt, 15)
    econ = lookup.avg_economy_last_n("3.0:4.0", dt, 15)
    assert wkts == pytest.approx(2.0)   # (3 + 1) / 2
    assert econ == pytest.approx(8.0)   # (6.0 + 10.0) / 2


def test_won_last_game_at_ground_uses_ground_filter():
    df_match, df_bat, df_bowl = _make_sample_tables()
    lookup = HistoricalLookup.from_dataframes(df_match, df_bat, df_bowl)
    dt = pd.Timestamp("2022-01-10")

    # Overall last game for TeamA was match 2 (2022-01-05 at ground 20): TeamA WON (1)
    assert lookup.won_last_game(100, dt) == 1
    # At ground 10, TeamA last played match 1 (2022-01-01): TeamA LOST (-1)
    assert lookup.won_last_game_at_ground(100, dt, 10) == -1
    # At ground 999 (never played), returns 0
    assert lookup.won_last_game_at_ground(100, dt, 999) == 0


def test_build_feature_table_has_no_future_leakage_and_sorts_chronologically():
    df_match, df_bat, df_bowl = _make_sample_tables()
    lookup = HistoricalLookup.from_dataframes(df_match, df_bat, df_bowl)
    # Reverse row order before building features
    unsorted_input = df_match.iloc[[2, 0]].copy()
    feat = build_feature_table(unsorted_input, lookup, is_labeled=True)

    assert list(feat["match_id"]) == [1, 3]
    # Match 1 has no prior history -> team_avg_wickets_last15 is NaN (not imputed across dataset)
    assert np.isnan(feat.loc[0, "ratio_avg_runs_last_15"])
    # Match 3 (2022-01-20) must use match 1 & 2 only (never match 3 itself)
    assert feat.loc[1, "won_last_game_at_ground1"] == -1
    assert feat.loc[1, "won_last_game_1"] == 1
