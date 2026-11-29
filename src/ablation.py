"""Ablation study for Crickcast Phase 3.

Evaluates incremental model configurations on the chronological 2023 hold-out
set (trained strictly on 2022 data):
1. Baseline tabular features (Phase 1)
2. + Causal Elo ratings (Phase 2)
3. + GNN player embeddings (Phase 3)
4. + 1D CNN sequence predictions (Phase 3)
5. Full stacking ensemble (all features)

Results are written to ``reports/ablation_table.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.cnn_seq import predict_cnn, prepare_sequences, train_cnn
from src.elo import build_elo_features
from src.gnn import get_team_embeddings, run_gnn_pipeline
from src.stacking import evaluate_model, fit_stacker, predict_stacker

META_COLS = {
    "match_id", "match_dt", "season", "year",
    "team1", "team2", "team1_id", "team2_id", "target",
}


def _parse_roster(roster_str: object) -> List[int]:
    if pd.isna(roster_str):
        return []
    out: List[int] = []
    for tok in str(roster_str).split(":"):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(int(float(tok)))
        except ValueError:
            continue
    return out


def add_gnn_features(
    df: pd.DataFrame,
    player_embed_df: pd.DataFrame,
    match_scorecard_path: str = "data/664389efa0868_match_level_scorecard.csv",
) -> pd.DataFrame:
    """Add mean player embedding difference (team1 - team2) to ``df``."""
    embed_dim = len(player_embed_df.iloc[0]["embedding"])
    roster_map = {}
    if Path(match_scorecard_path).exists():
        mc = pd.read_csv(match_scorecard_path, usecols=["match id", "team1_roster_ids", "team2_roster_ids"])
        for _, r in mc.iterrows():
            roster_map[int(r["match id"])] = (
                _parse_roster(r["team1_roster_ids"]),
                _parse_roster(r["team2_roster_ids"]),
            )

    rows = []
    for _, row in df.iterrows():
        mid = int(row["match_id"])
        r1, r2 = roster_map.get(mid, ([], []))
        e1 = get_team_embeddings(mid, r1, player_embed_df)
        e2 = get_team_embeddings(mid, r2, player_embed_df)
        rows.append(e1 - e2)

    embed_df = pd.DataFrame(
        np.stack(rows, axis=0),
        columns=[f"gnn_diff_{i}" for i in range(embed_dim)],
        index=df.index,
    )
    return pd.concat([df, embed_df], axis=1)


def add_cnn_feature(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lookback: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train 1D CNN strictly on ``train_df`` and append ``cnn_pred`` to both splits."""
    X_tr, y_tr = prepare_sequences(train_df, lookback=lookback)
    train_out = train_df.copy()
    test_out = test_df.copy()

    if len(X_tr) == 0:
        train_out["cnn_pred"] = 0.5
        test_out["cnn_pred"] = 0.5
        return train_out, test_out

    cnn_model = train_cnn(X_tr, y_tr, epochs=20)

    def _score(split_df: pd.DataFrame) -> np.ndarray:
        split_sorted = split_df.copy()
        split_sorted["match_dt"] = pd.to_datetime(split_sorted["match_dt"])
        split_sorted = split_sorted.sort_values(["team1_id", "match_dt"])
        X_s, _ = prepare_sequences(split_sorted, lookback=lookback)
        preds = np.full(len(split_sorted), 0.5, dtype=np.float32)
        if len(X_s) > 0:
            p_s = predict_cnn(cnn_model, X_s)
            idxs: List[int] = []
            offset = 0
            for _, grp in split_sorted.groupby("team1_id"):
                if len(grp) > lookback:
                    n = len(grp) - lookback
                    idxs.extend(range(offset + lookback, offset + len(grp)))
                offset += len(grp)
            preds[idxs] = p_s
        s = pd.Series(preds, index=split_sorted.index)
        return s.reindex(split_df.index).to_numpy()

    train_out["cnn_pred"] = _score(train_df)
    # Use train + test history causally so 2023 matches have full 15-game lookback.
    combined = pd.concat([train_df, test_df], ignore_index=True)
    combined_scores = _score(combined)
    test_out["cnn_pred"] = combined_scores[len(train_df):]
    return train_out, test_out


def _feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in META_COLS]


def main() -> None:
    df = pd.read_csv("reports/clean_train_features.csv")

    # Merge causal Elo features if match scorecard is available.
    mc_path = Path("data/664389efa0868_match_level_scorecard.csv")
    has_elo = mc_path.exists()
    if has_elo:
        mc = pd.read_csv(mc_path)
        elo_df = build_elo_features(mc)[["match id", "elo_diff", "elo_win_prob_team1"]]
        df = df.merge(elo_df, left_on="match_id", right_on="match id", how="left").drop(columns=["match id"])

    base_cols = [c for c in _feature_cols(df) if c not in {"elo_diff", "elo_win_prob_team1"}]
    train_df = df[df["year"] == 2022].reset_index(drop=True)
    test_df = df[df["year"] == 2023].reset_index(drop=True)
    y_train = train_df["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    results = []

    # 1. Baseline tabular features (Phase 1)
    stacker = fit_stacker(train_df[base_cols], y_train)
    results.append({"config": "1. Baseline (Tabular)", **evaluate_model(y_test, predict_stacker(stacker, test_df[base_cols]))})

    # 2. + Elo Ratings (Phase 2)
    if has_elo:
        elo_cols = base_cols + ["elo_diff", "elo_win_prob_team1"]
        stacker = fit_stacker(train_df[elo_cols], y_train)
        results.append({"config": "2. + Elo Ratings", **evaluate_model(y_test, predict_stacker(stacker, test_df[elo_cols]))})

    # 3. + GNN Player Embeddings (Phase 3)
    player_embed_df = run_gnn_pipeline()
    tr_gnn = add_gnn_features(train_df, player_embed_df)
    te_gnn = add_gnn_features(test_df, player_embed_df)
    gnn_cols = base_cols + [c for c in tr_gnn.columns if c.startswith("gnn_diff_")]
    stacker = fit_stacker(tr_gnn[gnn_cols], y_train)
    results.append({"config": "3. + GNN Embeddings", **evaluate_model(y_test, predict_stacker(stacker, te_gnn[gnn_cols]))})

    # 4. + 1D CNN Sequence Predictions (Phase 3)
    tr_cnn, te_cnn = add_cnn_feature(train_df[base_cols + ["match_id", "match_dt", "team1_id", "target"]], test_df[base_cols + ["match_id", "match_dt", "team1_id", "target"]])
    cnn_cols = base_cols + ["cnn_pred"]
    stacker = fit_stacker(tr_cnn[cnn_cols], y_train)
    results.append({"config": "4. + 1D CNN Sequence", **evaluate_model(y_test, predict_stacker(stacker, te_cnn[cnn_cols]))})

    # 5. Full Stacking Ensemble (Tabular + Elo + GNN + CNN)
    tr_full = tr_gnn.copy()
    te_full = te_gnn.copy()
    tr_full["cnn_pred"] = tr_cnn["cnn_pred"]
    te_full["cnn_pred"] = te_cnn["cnn_pred"]
    full_cols = _feature_cols(tr_full)
    stacker = fit_stacker(tr_full[full_cols], y_train)
    results.append({"config": "5. Full Stacking Ensemble", **evaluate_model(y_test, predict_stacker(stacker, te_full[full_cols]))})

    out_path = Path("reports/ablation_table.csv")
    out_df = pd.DataFrame(results)
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"\nAblation table written to {out_path}")


if __name__ == "__main__":
    main()
