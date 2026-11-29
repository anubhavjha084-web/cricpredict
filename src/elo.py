"""Elo rating system for cricket teams.

Builds causal Elo ratings: for each match, the rating used is based strictly
on results *before* that match.  Provides team-strength features that
complement the hand-built rolling statistics in src/features.py.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


DEFAULT_K = 32
DEFAULT_INITIAL_RATING = 1500.0


class EloSystem:
    """Standard Elo rating tracker for two-player (team) zero-sum games."""

    def __init__(self, k: float = DEFAULT_K, initial: float = DEFAULT_INITIAL_RATING) -> None:
        self.k = k
        self.initial = initial
        self.ratings: Dict[int, float] = {}

    def get(self, team_id: int) -> float:
        return self.ratings.get(team_id, self.initial)

    @staticmethod
    def _expected(ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def update(self, team_a: int, team_b: int, winner_id: int) -> Tuple[float, float]:
        ra, rb = self.get(team_a), self.get(team_b)
        ea = self._expected(ra, rb)
        sa = 1.0 if winner_id == team_a else 0.0
        self.ratings[team_a] = ra + self.k * (sa - ea)
        self.ratings[team_b] = rb + self.k * ((1.0 - sa) - (1.0 - ea))
        return self.ratings[team_a], self.ratings[team_b]

    def predict(self, team_a: int, team_b: int) -> float:
        """Predict P(team_a wins) using current ratings."""
        return self._expected(self.get(team_a), self.get(team_b))


def build_elo_features(
    df_match: pd.DataFrame,
    k: float = DEFAULT_K,
    initial: float = DEFAULT_INITIAL_RATING,
) -> pd.DataFrame:
    """Return *df_match* augmented with causal Elo columns.

    New columns: elo_team1, elo_team2, elo_diff, elo_win_prob_team1.
    Ratings are recorded *before* each match, then updated with the result.
    """
    df = df_match.copy()
    df["match_dt"] = pd.to_datetime(df["match_dt"])
    df = df.sort_values(["match_dt", "match id"]).reset_index(drop=True)

    elo = EloSystem(k=k, initial=initial)
    cols: Dict[str, List[float]] = {
        "elo_team1": [], "elo_team2": [], "elo_diff": [], "elo_win_prob_team1": [],
    }

    for _, row in df.iterrows():
        t1, t2 = int(row["team1_id"]), int(row["team2_id"])
        r1, r2 = elo.get(t1), elo.get(t2)
        cols["elo_team1"].append(r1)
        cols["elo_team2"].append(r2)
        cols["elo_diff"].append(r1 - r2)
        cols["elo_win_prob_team1"].append(elo.predict(t1, t2))
        elo.update(t1, t2, int(row["winner_id"]))

    for col, vals in cols.items():
        df[col] = vals
    return df


def tune_elo_k(
    df_match: pd.DataFrame,
    k_values: Optional[List[float]] = None,
    burn_in: int = 50,
) -> pd.DataFrame:
    """Grid-search the K-factor that minimises log loss (after a burn-in window)."""
    from sklearn.metrics import log_loss as sk_log_loss

    if k_values is None:
        k_values = [8, 16, 24, 32, 40, 48, 64]

    rows = []
    for k in k_values:
        elo_df = build_elo_features(df_match, k=k)
        ev = elo_df.iloc[burn_in:]
        y = (ev["winner_id"] == ev["team1_id"]).astype(int)
        p = ev["elo_win_prob_team1"].clip(1e-6, 1 - 1e-6)
        rows.append({
            "k": k,
            "log_loss": float(sk_log_loss(y, p)),
            "accuracy": float((y == (p > 0.5).astype(int)).mean()),
        })
    return pd.DataFrame(rows)


def elo_rating_history(df_match: pd.DataFrame, k: float = DEFAULT_K) -> pd.DataFrame:
    """Return a long-form table of (team_id, team, match_dt, elo) for plotting."""
    elo_df = build_elo_features(df_match, k=k)
    t1 = elo_df[["match_dt", "team1_id", "team1", "elo_team1"]].rename(
        columns={"team1_id": "team_id", "team1": "team", "elo_team1": "elo"}
    )
    t2 = elo_df[["match_dt", "team2_id", "team2", "elo_team2"]].rename(
        columns={"team2_id": "team_id", "team2": "team", "elo_team2": "elo"}
    )
    return (
        pd.concat([t1, t2], ignore_index=True)
        .sort_values(["team_id", "match_dt"])
        .reset_index(drop=True)
    )
