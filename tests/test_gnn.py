"""Unit tests for the GNN module.

The test only checks that the pipeline runs without error and returns a
DataFrame with a ``player_id`` column and an ``embedding`` column of numpy
arrays.
"""

import pandas as pd

from src.gnn import run_gnn_pipeline, _GNN_AVAILABLE

def test_gnn_pipeline_returns_embeddings():
    embed_df = run_gnn_pipeline(
        batsman_csv="data/663e2b548c98c_batsman_level_scorecard.csv",
        bowler_csv="data/663e2b2c60743_bowler_level_scorecard.csv",
    )
    assert isinstance(embed_df, pd.DataFrame)
    assert "player_id" in embed_df.columns
    assert "embedding" in embed_df.columns
    assert len(embed_df) > 0
    first = embed_df.iloc[0]["embedding"]
    assert hasattr(first, "shape")
    assert len(first.shape) == 1
