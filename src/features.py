"""Leak-free cricket match feature engineering for Crickcast.

Fixes all bugs identified in the original Crikcast.ipynb pipeline:
1. teamAvgRunsLastn: correctly selects the queried team's batting innings even when it was team2.
2. teamAvgStrikeRateLastn: computes actual batting strike rate (runs / balls * 100) rather than duplicating runs.
3. team_avg_wickets_last15: calls avg_wickets_last_n instead of avg_economy_last_n.
4. won_last_game_at_ground: calls won_last_game_at_ground(..., ground_id) instead of won_last_game(...).
5. Chronological ordering & strict (< match_dt) lookback with zero train/test imputation leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FEATURE_COLUMNS: List[str] = [
    # Pre-match context (known before first ball)
    "toss_winner",
    "team1_chases",
    # Team batting / scoring form (strictly < match_dt)
    "ratio_avg_runs_last_15",
    "ratio_avg_runs_last_5",
    "ratio_strike_rate_last_15",
    "team_count_50runs_last15",
    "team_count_30runs_last15",
    # Team bowling form (strictly < match_dt)
    "team_avg_economy_last15",
    "team_avg_economy_last5",
    "team_avg_wickets_last15",
    # Top-player strength (strictly < match_dt)
    "best_batsman1",
    "best_batsman2",
    "runsratio",
    "best_bowler1",
    "best_bowler2",
    "wicketsratio",
    "best_strikerate1",
    "best_strikerate2",
    "best_economy1",
    "best_economy2",
    # Win percentage & head-to-head form (strictly < match_dt)
    "team_winp_last15",
    "team_winp_last5",
    "team_winp_last1",
    "team1_winp_team2_last15",
    "team1_winp_team2_last5",
    "won_last_game_1",
    "won_last_game_2",
    "won_last_game_at_ground1",
    "won_last_game_at_ground2",
    # Venue context (strictly < match_dt)
    "ground_avg_runs_last15",
    "ground_avg_runs_last5",
]


def _parse_roster_ids(player_list: object) -> List[float]:
    """Parse ':' separated roster IDs into clean float player IDs."""
    if player_list is None or (isinstance(player_list, float) and np.isnan(player_list)):
        return []
    ids: List[float] = []
    for token in str(player_list).split(":"):
        token = token.strip()
        if not token or token.lower() == "nan":
            continue
        try:
            ids.append(float(token))
        except ValueError:
            continue
    return ids


def prepare_match_history(df_match: pd.DataFrame) -> pd.DataFrame:
    """Normalize match-level history and derive team1_bat_inning cleanly."""
    df = df_match.copy()
    df["match_dt"] = pd.to_datetime(df["match_dt"])
    df["team1_bat_inning"] = np.where(
        ((df["team1"] == df["toss winner"]) & (df["toss decision"] == "bat"))
        | ((df["team2"] == df["toss winner"]) & (df["toss decision"] == "field")),
        1,
        2,
    )
    df = df.sort_values(["match_dt", "match id"]).reset_index(drop=True)
    return df


@dataclass
class HistoricalLookup:
    """Indexed historical lookup tables for fast, strictly causal (< date) feature queries."""

    match_by_team: Dict[int, pd.DataFrame]
    match_by_ground: Dict[int, pd.DataFrame]
    bat_by_player: Dict[float, pd.DataFrame]
    bowl_by_player: Dict[float, pd.DataFrame]

    @classmethod
    def from_dataframes(
        cls,
        df_match: pd.DataFrame,
        df_bat: pd.DataFrame,
        df_bowl: pd.DataFrame,
    ) -> "HistoricalLookup":
        matches = prepare_match_history(df_match)

        bat = df_bat.copy()
        bat["match_dt"] = pd.to_datetime(bat["match_dt"])
        bat = bat.dropna(subset=["batsman_id"]).sort_values(["match_dt", "match id"], ascending=[False, False])

        bowl = df_bowl.copy()
        bowl["match_dt"] = pd.to_datetime(bowl["match_dt"])
        bowl = bowl.dropna(subset=["bowler_id"]).sort_values(["match_dt", "match id"], ascending=[False, False])

        # Build per-team match history sorted descending by match_dt
        matches_desc = matches.sort_values(["match_dt", "match id"], ascending=[False, False])
        t1_groups = {int(k): v for k, v in matches_desc.groupby("team1_id", sort=False)}
        t2_groups = {int(k): v for k, v in matches_desc.groupby("team2_id", sort=False)}
        all_teams = set(t1_groups) | set(t2_groups)
        match_by_team: Dict[int, pd.DataFrame] = {}
        for tid in all_teams:
            parts = []
            if tid in t1_groups:
                parts.append(t1_groups[tid])
            if tid in t2_groups:
                parts.append(t2_groups[tid])
            combined = pd.concat(parts, ignore_index=True).sort_values(
                ["match_dt", "match id"], ascending=[False, False]
            )
            match_by_team[tid] = combined

        match_by_ground = {
            int(k): v.reset_index(drop=True)
            for k, v in matches_desc.groupby("ground_id", sort=False)
        }
        bat_by_player = {
            float(k): v.reset_index(drop=True)
            for k, v in bat.groupby("batsman_id", sort=False)
        }
        bowl_by_player = {
            float(k): v.reset_index(drop=True)
            for k, v in bowl.groupby("bowler_id", sort=False)
        }

        return cls(
            match_by_team=match_by_team,
            match_by_ground=match_by_ground,
            bat_by_player=bat_by_player,
            bowl_by_player=bowl_by_player,
        )

    def _team_matches_before(self, team_id: int, date: pd.Timestamp, n: Optional[int] = None) -> pd.DataFrame:
        df_team = self.match_by_team.get(int(team_id))
        if df_team is None or df_team.empty:
            return pd.DataFrame()
        rel = df_team[df_team["match_dt"] < date]
        return rel.head(n) if n is not None else rel

    def _player_matches_before(
        self, player_id: float, date: pd.Timestamp, n: int, bat_or_bowl: str
    ) -> pd.DataFrame:
        store = self.bat_by_player if bat_or_bowl == "bat" else self.bowl_by_player
        df_p = store.get(float(player_id))
        if df_p is None or df_p.empty:
            return pd.DataFrame()
        return df_p[df_p["match_dt"] < date].head(n)

    def _team_batting_innings(self, team_id: int, date: pd.Timestamp, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (runs, balls) arrays for the team's own batting innings in its last n games."""
        rel = self._team_matches_before(team_id, date, n)
        if rel.empty:
            return np.array([], dtype=float), np.array([], dtype=float)
        batted_first = (rel["team1_id"].to_numpy() == int(team_id)) == (rel["team1_bat_inning"].to_numpy() == 1)
        runs = np.where(batted_first, rel["inning1_runs"].to_numpy(dtype=float), rel["inning2_runs"].to_numpy(dtype=float))
        balls = np.where(batted_first, rel["inning1_balls"].to_numpy(dtype=float), rel["inning2_balls"].to_numpy(dtype=float))
        return runs, balls

    def team_avg_runs_last_n(self, team_id: int, date: pd.Timestamp, n: int) -> float:
        """Average runs scored by `team_id` in its last `n` games before `date`."""
        runs, _ = self._team_batting_innings(team_id, date, n)
        valid = runs[~np.isnan(runs)]
        return float(valid.mean()) if valid.size > 0 else np.nan

    def team_avg_strike_rate_last_n(self, team_id: int, date: pd.Timestamp, n: int) -> float:
        """Average team batting strike rate (runs / balls * 100) in last `n` games before `date`."""
        runs, balls = self._team_batting_innings(team_id, date, n)
        mask = (~np.isnan(runs)) & (~np.isnan(balls)) & (balls > 0)
        if not np.any(mask):
            return np.nan
        sr = (runs[mask] / balls[mask]) * 100.0
        return float(sr.mean())

    def no_thresholds_last_n(self, player_list: object, date: pd.Timestamp, n: int, threshold: int) -> float:
        """Total count of innings >= `threshold` runs across roster players' last `n` batting games."""
        total = 0.0
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bat")
            if not rel.empty:
                total += float((rel["runs"].to_numpy(dtype=float) >= threshold).sum())
        return total

    def top_three_batsmen_runs(self, player_list: object, date: pd.Timestamp, n: int) -> float:
        """Sum of last-n runs of the top 3 batters on the roster."""
        totals: List[float] = []
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bat")
            totals.append(float(np.nansum(rel["runs"])) if not rel.empty else 0.0)
        totals.sort(reverse=True)
        return float(sum(totals[:3]))

    def top_three_bowlers_wickets(self, player_list: object, date: pd.Timestamp, n: int) -> float:
        """Sum of last-n wickets of the top 3 bowlers on the roster."""
        totals: List[float] = []
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bowl")
            totals.append(float(np.nansum(rel["wicket_count"])) if not rel.empty else 0.0)
        totals.sort(reverse=True)
        return float(sum(totals[:3]))

    def top_three_batsmen_strike_rates(self, player_list: object, date: pd.Timestamp, n: int = 15) -> float:
        """Mean strike rate of top 3 qualified batters (avg runs > 20 in last n games)."""
        srs: List[float] = []
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bat")
            if rel.empty:
                continue
            total_runs = float(np.nansum(rel["runs"]))
            total_balls = float(np.nansum(rel["balls_faced"]))
            avg_runs = total_runs / len(rel)
            if avg_runs > 20.0 and total_balls > 0.0:
                srs.append((total_runs / total_balls) * 100.0)
        srs.sort(reverse=True)
        return float(np.mean(srs[:3])) if srs else np.nan

    def top_three_bowlers_economy(self, player_list: object, date: pd.Timestamp, n: int = 15) -> float:
        """Mean economy rate of best 3 qualified bowlers (avg overs > 2 in last n games)."""
        econs: List[float] = []
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bowl")
            if rel.empty:
                continue
            total_runs = float(np.nansum(rel["runs"]))
            total_overs = float(np.nansum(rel["balls_bowled"])) / 6.0
            avg_overs = total_overs / len(rel)
            if avg_overs > 2.0 and total_overs > 0.0:
                econs.append(total_runs / total_overs)
        econs.sort()
        return float(np.mean(econs[:3])) if econs else np.nan

    def avg_economy_last_n(self, player_list: object, date: pd.Timestamp, n: int) -> float:
        """Mean bowling economy across roster players with recent bowling history."""
        vals: List[float] = []
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bowl")
            if not rel.empty:
                m = rel["economy"].dropna()
                if not m.empty:
                    vals.append(float(m.mean()))
        return float(np.mean(vals)) if vals else np.nan

    def avg_wickets_last_n(self, player_list: object, date: pd.Timestamp, n: int) -> float:
        """Mean wickets per bowling innings across roster players with recent bowling history."""
        vals: List[float] = []
        for pid in _parse_roster_ids(player_list):
            rel = self._player_matches_before(pid, date, n, "bowl")
            if not rel.empty:
                m = rel["wicket_count"].dropna()
                if not m.empty:
                    vals.append(float(m.mean()))
        return float(np.mean(vals)) if vals else np.nan

    def winp_last_n(self, team_id: int, date: pd.Timestamp, n: int) -> float:
        """Win percentage (0-100) for `team_id` in its last `n` games before `date`."""
        rel = self._team_matches_before(team_id, date, n)
        if rel.empty:
            return 0.0
        wins = int((rel["winner_id"] == int(team_id)).sum())
        return round(wins * 100.0 / len(rel), 2) if wins > 0 else 0.0

    def winp_h2h_last_n(self, team1_id: int, team2_id: int, date: pd.Timestamp, n: int) -> float:
        """Win percentage (0-100) of `team1_id` against `team2_id` in last `n` meetings before `date`."""
        rel = self._team_matches_before(team1_id, date, n=None)
        if rel.empty:
            return 0.0
        t1, t2 = int(team1_id), int(team2_id)
        h2h = rel[((rel["team1_id"] == t1) & (rel["team2_id"] == t2)) | ((rel["team1_id"] == t2) & (rel["team2_id"] == t1))].head(n)
        if h2h.empty:
            return 0.0
        wins = int((h2h["winner_id"] == t1).sum())
        return round(wins * 100.0 / len(h2h), 2) if wins > 0 else 0.0

    def won_last_game(self, team_id: int, date: pd.Timestamp) -> int:
        """1 if team won its previous match, -1 if lost, 0 if no prior match."""
        rel = self._team_matches_before(team_id, date, n=1)
        if rel.empty:
            return 0
        return 1 if int(rel.iloc[0]["winner_id"]) == int(team_id) else -1

    def won_last_game_at_ground(self, team_id: int, date: pd.Timestamp, ground_id: int) -> int:
        """1 if team won its previous match at `ground_id`, -1 if lost, 0 if no prior match there."""
        rel = self._team_matches_before(team_id, date, n=None)
        if rel.empty:
            return 0
        rel_ground = rel[rel["ground_id"] == int(ground_id)]
        if rel_ground.empty:
            return 0
        return 1 if int(rel_ground.iloc[0]["winner_id"]) == int(team_id) else -1

    def avg_runs_ground(self, ground_id: int, date: pd.Timestamp, n: int) -> float:
        """Average innings runs at `ground_id` over the last `n` games before `date`."""
        df_g = self.match_by_ground.get(int(ground_id))
        if df_g is None or df_g.empty:
            return np.nan
        rel = df_g[df_g["match_dt"] < date].head(n)
        if rel.empty:
            return np.nan
        avg_inn = (rel["inning1_runs"] + rel["inning2_runs"]) / 2.0
        return float(avg_inn.mean())


def build_feature_table(
    df_matches: pd.DataFrame,
    lookup: HistoricalLookup,
    is_labeled: bool = True,
) -> pd.DataFrame:
    """Build leak-free, chronologically sorted match-level feature table.

    Leaves missing historical values as NaN so imputation can be fit strictly
    within training folds (zero train/test leakage).
    """
    df = df_matches.copy()
    df["match_dt"] = pd.to_datetime(df["match_dt"])
    df = df.sort_values(["match_dt", "match id"]).reset_index(drop=True)

    rows: List[Dict[str, object]] = []
    # Iterate cleanly with zip on needed columns
    match_ids = df["match id"].tolist()
    match_dts = df["match_dt"].tolist()
    t1_ids = df["team1_id"].astype(int).tolist()
    t2_ids = df["team2_id"].astype(int).tolist()
    t1_names = df["team1"].tolist()
    t2_names = df["team2"].tolist()
    t1_rosters = df["team1_roster_ids"].tolist()
    t2_rosters = df["team2_roster_ids"].tolist()
    toss_winners = df["toss winner"].tolist()
    toss_decisions = df["toss decision"].tolist()
    ground_ids = df["ground_id"].astype(int).tolist()
    seasons = df["season"].tolist()

    targets = (df["winner_id"] == df["team1_id"]).astype(int).tolist() if is_labeled else [np.nan] * len(df)

    n_total = len(df)
    for i in range(n_total):
        if i % 100 == 0:
            print(f"  Building features: {i}/{n_total} matches ...", flush=True)
        dt = match_dts[i]
        t1, t2 = t1_ids[i], t2_ids[i]
        r1, r2 = t1_rosters[i], t2_rosters[i]
        gid = ground_ids[i]
        tw = toss_winners[i]
        td = toss_decisions[i]

        toss_win_flag = int(tw == t1_names[i])
        team1_chases = int(((tw == t1_names[i]) and (td == "field")) or ((tw == t2_names[i]) and (td == "bat")))

        t1_runs15 = lookup.team_avg_runs_last_n(t1, dt, 15)
        t2_runs15 = lookup.team_avg_runs_last_n(t2, dt, 15)
        t1_runs5 = lookup.team_avg_runs_last_n(t1, dt, 5)
        t2_runs5 = lookup.team_avg_runs_last_n(t2, dt, 5)
        t1_sr15 = lookup.team_avg_strike_rate_last_n(t1, dt, 15)
        t2_sr15 = lookup.team_avg_strike_rate_last_n(t2, dt, 15)

        t1_50s = lookup.no_thresholds_last_n(r1, dt, 15, 50)
        t2_50s = lookup.no_thresholds_last_n(r2, dt, 15, 50)
        t1_30s = lookup.no_thresholds_last_n(r1, dt, 15, 30)
        t2_30s = lookup.no_thresholds_last_n(r2, dt, 15, 30)

        t1_econ15 = lookup.avg_economy_last_n(r1, dt, 15)
        t2_econ15 = lookup.avg_economy_last_n(r2, dt, 15)
        t1_econ5 = lookup.avg_economy_last_n(r1, dt, 5)
        t2_econ5 = lookup.avg_economy_last_n(r2, dt, 5)
        t1_wkts15 = lookup.avg_wickets_last_n(r1, dt, 15)
        t2_wkts15 = lookup.avg_wickets_last_n(r2, dt, 15)

        best_bat1 = lookup.top_three_batsmen_runs(r1, dt, 15)
        best_bat2 = lookup.top_three_batsmen_runs(r2, dt, 15)
        best_bowl1 = lookup.top_three_bowlers_wickets(r1, dt, 15)
        best_bowl2 = lookup.top_three_bowlers_wickets(r2, dt, 15)

        t1_wp15 = lookup.winp_last_n(t1, dt, 15)
        t2_wp15 = lookup.winp_last_n(t2, dt, 15)
        t1_wp5 = lookup.winp_last_n(t1, dt, 5)
        t2_wp5 = lookup.winp_last_n(t2, dt, 5)
        t1_wp1 = lookup.winp_last_n(t1, dt, 1)
        t2_wp1 = lookup.winp_last_n(t2, dt, 1)

        rec: Dict[str, object] = {
            "match_id": match_ids[i],
            "match_dt": dt,
            "season": seasons[i],
            "year": dt.year,
            "team1": t1_names[i],
            "team2": t2_names[i],
            "team1_id": t1,
            "team2_id": t2,
            "toss_winner": toss_win_flag,
            "team1_chases": team1_chases,
            "ratio_avg_runs_last_15": (t1_runs15 + 1.0) / (t2_runs15 + 1.0) if not (np.isnan(t1_runs15) or np.isnan(t2_runs15)) else np.nan,
            "ratio_avg_runs_last_5": (t1_runs5 + 1.0) / (t2_runs5 + 1.0) if not (np.isnan(t1_runs5) or np.isnan(t2_runs5)) else np.nan,
            "ratio_strike_rate_last_15": (t1_sr15 + 1.0) / (t2_sr15 + 1.0) if not (np.isnan(t1_sr15) or np.isnan(t2_sr15)) else np.nan,
            "team_count_50runs_last15": (t1_50s + 1.0) / (t2_50s + 1.0),
            "team_count_30runs_last15": (t1_30s + 1.0) / (t2_30s + 1.0),
            "team_avg_economy_last15": (t1_econ15 + 1.0) / (t2_econ15 + 1.0) if not (np.isnan(t1_econ15) or np.isnan(t2_econ15)) else np.nan,
            "team_avg_economy_last5": (t1_econ5 + 1.0) / (t2_econ5 + 1.0) if not (np.isnan(t1_econ5) or np.isnan(t2_econ5)) else np.nan,
            "team_avg_wickets_last15": (t1_wkts15 + 1.0) / (t2_wkts15 + 1.0) if not (np.isnan(t1_wkts15) or np.isnan(t2_wkts15)) else np.nan,
            "best_batsman1": best_bat1,
            "best_batsman2": best_bat2,
            "runsratio": (best_bat1 + 1.0) / (best_bat2 + 1.0),
            "best_bowler1": best_bowl1,
            "best_bowler2": best_bowl2,
            "wicketsratio": (best_bowl1 + 1.0) / (best_bowl2 + 1.0),
            "best_strikerate1": lookup.top_three_batsmen_strike_rates(r1, dt, 15),
            "best_strikerate2": lookup.top_three_batsmen_strike_rates(r2, dt, 15),
            "best_economy1": lookup.top_three_bowlers_economy(r1, dt, 15),
            "best_economy2": lookup.top_three_bowlers_economy(r2, dt, 15),
            "team_winp_last15": (t1_wp15 + 1.0) / (t2_wp15 + 1.0),
            "team_winp_last5": (t1_wp5 + 1.0) / (t2_wp5 + 1.0),
            "team_winp_last1": (t1_wp1 + 1.0) / (t2_wp1 + 1.0),
            "team1_winp_team2_last15": lookup.winp_h2h_last_n(t1, t2, dt, 15),
            "team1_winp_team2_last5": lookup.winp_h2h_last_n(t1, t2, dt, 5),
            "won_last_game_1": lookup.won_last_game(t1, dt),
            "won_last_game_2": lookup.won_last_game(t2, dt),
            "won_last_game_at_ground1": lookup.won_last_game_at_ground(t1, dt, gid),
            "won_last_game_at_ground2": lookup.won_last_game_at_ground(t2, dt, gid),
            "ground_avg_runs_last15": lookup.avg_runs_ground(gid, dt, 15),
            "ground_avg_runs_last5": lookup.avg_runs_ground(gid, dt, 5),
        }
        if is_labeled:
            rec["target"] = targets[i]
        rows.append(rec)

    return pd.DataFrame(rows)


def load_datasets(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CSV datasets from local `data/` directory."""
    train = pd.read_csv(data_dir / "663e2b6d54457_train_data_with_samplefeatures.csv")
    test = pd.read_csv(data_dir / "6644a1e287df6_test_data_with_samplefeatures.csv")
    match_score = pd.read_csv(data_dir / "664389efa0868_match_level_scorecard.csv")
    batsman = pd.read_csv(data_dir / "663e2b548c98c_batsman_level_scorecard.csv")
    bowler = pd.read_csv(data_dir / "663e2b2c60743_bowler_level_scorecard.csv")
    return train, test, match_score, batsman, bowler
