"""SQL-based feature engineering using SQLite window functions.

Demonstrates the same rolling statistics computed in src/features.py but
written in pure SQL with window functions and CTEs — a data-analyst
portfolio piece (interviewers ask about SQL constantly).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def create_database(data_dir: Path = DATA_DIR) -> sqlite3.Connection:
    """Load all cricket CSVs into an in-memory SQLite database."""
    conn = sqlite3.connect(":memory:")
    for name, table in [
        ("664389efa0868_match_level_scorecard.csv", "match_scorecard"),
        ("663e2b6d54457_train_data_with_samplefeatures.csv", "train_matches"),
        ("663e2b548c98c_batsman_level_scorecard.csv", "batsman_scorecard"),
        ("663e2b2c60743_bowler_level_scorecard.csv", "bowler_scorecard"),
    ]:
        pd.read_csv(data_dir / name).to_sql(table, conn, index=False, if_exists="replace")
    return conn


# ---------------------------------------------------------------------------
# SQL queries demonstrating window functions, CTEs, and aggregations
# ---------------------------------------------------------------------------

TEAM_MATCH_VIEW_SQL = """
-- Normalised team-perspective view: one row per team per match
CREATE VIEW IF NOT EXISTS team_match_v AS
WITH base AS (
    SELECT
        "match id"  AS match_id,
        match_dt,
        team1, team2,
        team1_id, team2_id,
        ground_id,
        winner_id,
        inning1_runs, inning2_runs,
        inning1_balls, inning2_balls,
        "toss winner" AS toss_winner,
        "toss decision" AS toss_decision,
        CASE
            WHEN (team1 = "toss winner" AND "toss decision" = 'bat')
              OR (team2 = "toss winner" AND "toss decision" = 'field')
            THEN 1 ELSE 2
        END AS team1_bat_inning
    FROM match_scorecard
)
-- Team 1 perspective
SELECT match_id, match_dt, ground_id,
       team1_id AS team_id, team1 AS team_name,
       team2_id AS opponent_id, team2 AS opponent_name,
       CASE WHEN team1_bat_inning = 1 THEN inning1_runs  ELSE inning2_runs  END AS bat_runs,
       CASE WHEN team1_bat_inning = 1 THEN inning1_balls ELSE inning2_balls END AS bat_balls,
       CASE WHEN winner_id = team1_id THEN 1 ELSE 0 END AS won
FROM base
UNION ALL
-- Team 2 perspective
SELECT match_id, match_dt, ground_id,
       team2_id AS team_id, team2 AS team_name,
       team1_id AS opponent_id, team1 AS opponent_name,
       CASE WHEN team1_bat_inning = 1 THEN inning2_runs  ELSE inning1_runs  END AS bat_runs,
       CASE WHEN team1_bat_inning = 1 THEN inning2_balls ELSE inning1_balls END AS bat_balls,
       CASE WHEN winner_id = team2_id THEN 1 ELSE 0 END AS won
FROM base;
"""


ROLLING_TEAM_STATS_SQL = """
-- Rolling batting and win-rate features per team (window functions)
SELECT
    team_id, team_name, match_id, match_dt, bat_runs,
    ROUND(CAST(bat_runs AS REAL) / NULLIF(bat_balls, 0) * 100.0, 2) AS strike_rate,
    -- Rolling averages (last 15 / last 5 preceding rows, excluding current)
    ROUND(AVG(bat_runs)   OVER w15, 2) AS avg_runs_last15,
    ROUND(AVG(bat_runs)   OVER w5,  2) AS avg_runs_last5,
    ROUND(AVG(CAST(bat_runs AS REAL) / NULLIF(bat_balls, 0) * 100.0) OVER w15, 2)
        AS avg_sr_last15,
    -- Win percentages
    ROUND(AVG(won * 1.0) OVER w15, 3) AS win_pct_last15,
    ROUND(AVG(won * 1.0) OVER w5,  3) AS win_pct_last5,
    ROUND(AVG(won * 1.0) OVER w1,  3) AS win_pct_last1
FROM team_match_v
WINDOW
    w15 AS (PARTITION BY team_id ORDER BY match_dt
            ROWS BETWEEN 15 PRECEDING AND 1 PRECEDING),
    w5  AS (PARTITION BY team_id ORDER BY match_dt
            ROWS BETWEEN  5 PRECEDING AND 1 PRECEDING),
    w1  AS (PARTITION BY team_id ORDER BY match_dt
            ROWS BETWEEN  1 PRECEDING AND 1 PRECEDING)
ORDER BY team_id, match_dt;
"""


HEAD_TO_HEAD_SQL = """
-- Head-to-head record between every pair of teams
SELECT
    team_name,
    opponent_name,
    COUNT(*)                          AS matches_played,
    SUM(won)                          AS wins,
    ROUND(AVG(won * 1.0), 3)         AS win_rate,
    ROUND(AVG(bat_runs), 1)          AS avg_runs_vs_opponent
FROM team_match_v
GROUP BY team_id, opponent_id
HAVING matches_played >= 3
ORDER BY win_rate DESC;
"""


VENUE_STATS_SQL = """
-- Venue-level statistics: average runs and chase-win rate per ground
WITH venue AS (
    SELECT
        m.ground_id,
        m."match id"  AS match_id,
        m.inning1_runs,
        m.inning2_runs,
        CASE
            WHEN (m.team1 = m."toss winner" AND m."toss decision" = 'bat')
              OR (m.team2 = m."toss winner" AND m."toss decision" = 'field')
            THEN m.team1_id ELSE m.team2_id
        END AS bat_first_id,
        m.winner_id
    FROM match_scorecard m
)
SELECT
    ground_id,
    COUNT(*)                                     AS matches,
    ROUND(AVG(inning1_runs + inning2_runs), 1)   AS avg_total_runs,
    ROUND(AVG(inning1_runs), 1)                  AS avg_1st_innings,
    ROUND(AVG(inning2_runs), 1)                  AS avg_2nd_innings,
    ROUND(AVG(CASE WHEN winner_id != bat_first_id THEN 1.0 ELSE 0.0 END), 3)
        AS chase_win_rate
FROM venue
GROUP BY ground_id
HAVING matches >= 5
ORDER BY chase_win_rate DESC;
"""


GROUND_AVG_RUNS_WINDOW_SQL = """
-- Per-ground rolling average total runs using a window function
SELECT
    ground_id,
    match_id,
    match_dt,
    inning1_runs + inning2_runs AS total_runs,
    ROUND(
        AVG(inning1_runs + inning2_runs) OVER (
            PARTITION BY ground_id ORDER BY match_dt
            ROWS BETWEEN 15 PRECEDING AND 1 PRECEDING
        ), 1
    ) AS avg_total_runs_last15
FROM (
    SELECT "match id" AS match_id, match_dt, ground_id,
           inning1_runs, inning2_runs
    FROM match_scorecard
)
ORDER BY ground_id, match_dt;
"""


def run_all_queries(conn: sqlite3.Connection) -> Dict[str, pd.DataFrame]:
    """Create the view and run all analytics queries; return named DataFrames."""
    conn.executescript(TEAM_MATCH_VIEW_SQL)
    return {
        "rolling_stats": pd.read_sql_query(ROLLING_TEAM_STATS_SQL, conn),
        "head_to_head": pd.read_sql_query(HEAD_TO_HEAD_SQL, conn),
        "venue_stats": pd.read_sql_query(VENUE_STATS_SQL, conn),
        "ground_rolling": pd.read_sql_query(GROUND_AVG_RUNS_WINDOW_SQL, conn),
    }
