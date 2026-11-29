"""Unit tests for the 1D CNN module.

The test builds a tiny synthetic dataset, trains the CNN, and checks that the
output probabilities are within [0, 1] and have the correct length.
"""

import numpy as np
import pandas as pd

from src.cnn_seq import prepare_sequences, train_cnn, predict_cnn

def test_cnn_training_and_prediction():
    # Create a minimal DataFrame with required columns.
    df = pd.DataFrame({
        "team_id": [1, 1, 1, 2, 2, 2],
        "match_dt": pd.date_range(start="2022-01-01", periods=6, freq="D"),
        "winner": [0, 1, 0, 1, 0, 1],
        "feat_a": np.random.rand(6),
        "feat_b": np.random.rand(6),
    })
    X, y = prepare_sequences(df, lookback=2)
    assert X.shape[0] > 0
    model = train_cnn(X, y, epochs=5)
    probs = predict_cnn(model, X)
    assert probs.shape == (X.shape[0],)
    assert np.all(probs >= 0) and np.all(probs <= 1)
