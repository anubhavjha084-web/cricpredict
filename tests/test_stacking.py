"""Unit tests for the stacking ensemble module."""

import numpy as np
import pandas as pd

from src.stacking import evaluate_model, fit_stacker, predict_stacker


def test_stacking_fit_and_predict():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "f1": rng.normal(size=40),
        "f2": rng.normal(size=40),
        "f3": rng.normal(size=40),
    })
    y = (X["f1"] + 0.5 * X["f2"] > 0).astype(int).to_numpy()

    stacker = fit_stacker(X, y)
    probs = predict_stacker(stacker, X)

    assert probs.shape == (40,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    metrics = evaluate_model(y, probs)
    assert set(metrics.keys()) == {"accuracy", "log_loss", "brier", "roc_auc"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
