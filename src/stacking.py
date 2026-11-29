"""Stacking ensemble utilities for Crickcast Phase 3.

Combines tabular gradient boosting models (XGBoost, LightGBM) and a scaled
Logistic Regression base learner using a LogisticRegression meta-learner.
Includes median imputation so missing values in pre-match features are handled
without leakage inside each CV fold.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def _make_base_estimators() -> list[Tuple[str, object]]:
    """Return a list of (name, estimator) tuples for stacking."""
    xgb = make_pipeline(
        SimpleImputer(strategy="median"),
        XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            verbosity=0,
            random_state=42,
        ),
    )
    lgb = make_pipeline(
        SimpleImputer(strategy="median"),
        LGBMClassifier(
            n_estimators=100,
            max_depth=-1,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            verbosity=-1,
            random_state=42,
        ),
    )
    logreg = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=500, n_jobs=1),
    )
    return [("xgb", xgb), ("lgb", lgb), ("logreg", logreg)]


def fit_stacker(X: pd.DataFrame, y: np.ndarray) -> StackingClassifier:
    """Fit a 5-fold stacking ensemble with a LogisticRegression meta-learner."""
    stacker = StackingClassifier(
        estimators=_make_base_estimators(),
        final_estimator=LogisticRegression(max_iter=500, n_jobs=1),
        cv=5,
        passthrough=False,
        stack_method="predict_proba",
        n_jobs=1,
    )
    stacker.fit(X, y)
    return stacker


def predict_stacker(stacker: StackingClassifier, X: pd.DataFrame) -> np.ndarray:
    """Return win-probability predictions from the stacked model."""
    return stacker.predict_proba(X)[:, 1]


def evaluate_model(y_true: np.ndarray, y_pred_prob: np.ndarray) -> dict:
    """Compute accuracy, log loss, Brier score, and ROC AUC."""
    y_pred = (y_pred_prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, y_pred_prob)),
        "brier": float(brier_score_loss(y_true, y_pred_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_prob)),
    }
