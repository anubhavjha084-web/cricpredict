"""Unit tests for the SQL feature-engineering module."""

import pandas as pd
import pytest

from src.sql_features import (
    TEAM_MATCH_VIEW_SQL,
    ROLLING_TEAM_STATS_SQL,
    HEAD_TO_HEAD_SQL,
    VENUE_STATS_SQL,
    GROUND_AVG_RUNS_WINDOW_SQL,
    create_database,
    run_all_queries,
)


def test_sql_constants_defined():
    """All SQL constants should be non-empty strings."""
    for name, sql in [
        ("TEAM_MATCH_VIEW_SQL", TEAM_MATCH_VIEW_SQL),
        ("ROLLING_TEAM_STATS_SQL", ROLLING_TEAM_STATS_SQL),
        ("HEAD_TO_HEAD_SQL", HEAD_TO_HEAD_SQL),
        ("VENUE_STATS_SQL", VENUE_STATS_SQL),
        ("GROUND_AVG_RUNS_WINDOW_SQL", GROUND_AVG_RUNS_WINDOW_SQL),
    ]:
        assert isinstance(sql, str) and len(sql) > 50, f"{name} is missing or too short"


def test_create_database_loads_tables():
    """create_database should load all four CSV tables into SQLite."""
    conn = create_database()
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn
    )["name"].tolist()
    conn.close()

    assert "match_scorecard" in tables
    assert "train_matches" in tables
    assert "batsman_scorecard" in tables
    assert "bowler_scorecard" in tables


def test_run_all_queries_returns_dataframes():
    """run_all_queries should return a dict of non-empty DataFrames."""
    conn = create_database()
    results = run_all_queries(conn)
    conn.close()

    assert isinstance(results, dict)
    expected_keys = {"rolling_stats", "head_to_head", "venue_stats", "ground_rolling"}
    assert set(results.keys()) == expected_keys

    for key, df in results.items():
        assert isinstance(df, pd.DataFrame), f"{key} is not a DataFrame"
        assert len(df) > 0, f"{key} is empty"


def test_rolling_stats_has_expected_columns():
    """The rolling_stats query should produce specific columns."""
    conn = create_database()
    results = run_all_queries(conn)
    conn.close()

    expected_cols = {
        "team_id", "team_name", "match_id", "match_dt",
        "bat_runs", "strike_rate",
        "avg_runs_last15", "avg_runs_last5",
        "win_pct_last15", "win_pct_last5", "win_pct_last1",
    }
    assert expected_cols.issubset(set(results["rolling_stats"].columns))
