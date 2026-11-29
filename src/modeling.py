"""Phase 1 modeling, baselines, temporal validation, tuning, and calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibrationDisplay
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import FEATURE_COLUMNS, HistoricalLookup, build_feature_table, load_datasets


optuna.logging.set_verbosity(optuna.logging.WARNING)
RANDOM_STATE = 42
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


class BaseRateClassifier(BaseEstimator, ClassifierMixin):
    """Constant baseline predicting training base rate and majority class."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseRateClassifier":
        y_arr = np.asarray(y, dtype=float)
        self.pos_rate_ = float(np.mean(y_arr))
        self.majority_class_ = int(self.pos_rate_ >= 0.5)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.majority_class_, dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = np.full(len(X), self.pos_rate_, dtype=float)
        return np.column_stack([1.0 - p1, p1])


class SingleFlagRuleClassifier(BaseEstimator, ClassifierMixin):
    """Deterministic binary heuristic with training-fold empirical class probabilities."""

    def __init__(self, column: str, threshold: float = 0.5, greater_than: bool = True) -> None:
        self.column = column
        self.threshold = threshold
        self.greater_than = greater_than

    def _flag(self, X: pd.DataFrame) -> np.ndarray:
        vals = X[self.column].to_numpy(dtype=float)
        if self.greater_than:
            return (np.nan_to_num(vals, nan=-np.inf) > self.threshold).astype(int)
        return (np.nan_to_num(vals, nan=np.inf) >= self.threshold).astype(int)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SingleFlagRuleClassifier":
        flag = self._flag(X)
        y_arr = np.asarray(y, dtype=float)
        base = float(np.mean(y_arr))
        self.p_when_1_ = float(np.mean(y_arr[flag == 1])) if np.any(flag == 1) else base
        self.p_when_0_ = float(np.mean(y_arr[flag == 0])) if np.any(flag == 0) else base
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._flag(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        flag = self._flag(X)
        p1 = np.where(flag == 1, self.p_when_1_, self.p_when_0_)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Return Accuracy, ROC AUC, Log Loss, and Brier Score."""
    y_prob_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_clipped)),
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "brier_score": float(brier_score_loss(y_true, y_prob_clipped)),
    }


def walk_forward_evaluate(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Run expanding-window TimeSeriesSplit evaluation with zero fold leakage."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof_preds: List[np.ndarray] = []
    oof_probs: List[np.ndarray] = []
    oof_true: List[np.ndarray] = []

    for train_idx, val_idx in tscv.split(X):
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds.append(model.predict(X.iloc[val_idx]))
        oof_probs.append(model.predict_proba(X.iloc[val_idx])[:, 1])
        oof_true.append(y.iloc[val_idx].to_numpy())

    y_all = np.concatenate(oof_true)
    p_all = np.concatenate(oof_preds)
    prob_all = np.concatenate(oof_probs)
    return compute_metrics(y_all, p_all, prob_all), y_all, prob_all


def tune_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 20) -> Dict[str, Any]:
    """Tune L2 regularization C for Logistic Regression using TimeSeriesSplit on log loss."""
    tscv = TimeSeriesSplit(n_splits=5)

    def objective(trial: optuna.Trial) -> float:
        c_val = trial.suggest_float("C", 1e-3, 10.0, log=True)
        losses = []
        for tr_idx, va_idx in tscv.split(X_train):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_STATE)),
            ])
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            losses.append(log_loss(y_train.iloc[va_idx], probs))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 35) -> Dict[str, Any]:
    """Tune XGBoost hyperparameters strictly on 2022 training data via TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=5)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 25, 250),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
            "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        losses = []
        for tr_idx, va_idx in tscv.split(X_train):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", XGBClassifier(**params, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1)),
            ])
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            losses.append(log_loss(y_train.iloc[va_idx], probs))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def tune_lightgbm(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 35) -> Dict[str, Any]:
    """Tune LightGBM hyperparameters strictly on 2022 training data via TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=5)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 25, 250),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "num_leaves": trial.suggest_int("num_leaves", 4, 24),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        losses = []
        for tr_idx, va_idx in tscv.split(X_train):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", LGBMClassifier(**params, random_state=RANDOM_STATE, verbose=-1, n_jobs=1)),
            ])
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            losses.append(log_loss(y_train.iloc[va_idx], probs))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def plot_calibration_and_comparison(
    y_test: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    results_df: pd.DataFrame,
    out_dir: Path = REPORTS_DIR,
) -> Tuple[Path, Path]:
    """Generate and save calibration curves and Phase 1 model comparison plots."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, probs in prob_dict.items():
        CalibrationDisplay.from_predictions(
            y_test,
            probs,
            n_bins=8,
            strategy="quantile",
            name=name,
            ax=ax,
        )
    ax.set_title("Probability Calibration Curve — Held-Out 2023 Season (n=445)")
    ax.grid(True, alpha=0.3)
    cal_path = out_dir / "calibration_curves.png"
    fig.tight_layout()
    fig.savefig(cal_path, dpi=150)
    plt.close(fig)

    holdout = results_df[results_df["split"] == "Held-out 2023"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = [("accuracy", "Accuracy (higher = better)"), ("log_loss", "Log Loss (lower = better)"), ("brier_score", "Brier Score (lower = better)")]
    for ax, (col, title) in zip(axes, metrics):
        bars = ax.barh(holdout["model"], holdout[col], color="#2a6f97")
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)
    comp_path = out_dir / "phase1_model_comparison.png"
    fig.tight_layout()
    fig.savefig(comp_path, dpi=150)
    plt.close(fig)

    return cal_path, comp_path


def run_phase1_benchmark(save_reports: bool = True) -> Dict[str, Any]:
    """Run end-to-end Phase 1 feature build, leakage-free CV, 2023 holdout, and tuning."""
    df_train_raw, df_test_raw, df_match, df_bat, df_bowl = load_datasets()
    lookup = HistoricalLookup.from_dataframes(df_match, df_bat, df_bowl)

    feat_df = build_feature_table(df_train_raw, lookup, is_labeled=True)
    # Chronological temporal split: 2022 train -> 2023 held-out final season
    train_2022 = feat_df[feat_df["year"] < 2023].reset_index(drop=True)
    test_2023 = feat_df[feat_df["year"] >= 2023].reset_index(drop=True)

    X_all = feat_df[FEATURE_COLUMNS]
    y_all = feat_df["target"]
    X_train = train_2022[FEATURE_COLUMNS]
    y_train = train_2022["target"]
    X_test = test_2023[FEATURE_COLUMNS]
    y_test = test_2023["target"]

    # Tune strictly on 2022 training data using TimeSeriesSplit
    best_lr_params = tune_logistic_regression(X_train, y_train, n_trials=20)
    best_xgb_params = tune_xgboost(X_train, y_train, n_trials=35)
    best_lgb_params = tune_lightgbm(X_train, y_train, n_trials=35)

    models: Dict[str, BaseEstimator] = {
        "Baseline: Always Team 1": BaseRateClassifier(),
        "Baseline: Toss Winner": SingleFlagRuleClassifier("toss_winner", threshold=0.5),
        "Baseline: Chasing Team": SingleFlagRuleClassifier("team1_chases", threshold=0.5),
        "Baseline: Win-% Heuristic": SingleFlagRuleClassifier("team_winp_last15", threshold=1.0),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**best_lr_params, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "XGBoost (Optuna-tuned)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(**best_xgb_params, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1)),
        ]),
        "LightGBM (Optuna-tuned)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(**best_lgb_params, random_state=RANDOM_STATE, verbose=-1, n_jobs=1)),
        ]),
    }

    rows: List[Dict[str, object]] = []
    holdout_probs: Dict[str, np.ndarray] = {}

    for name, est in models.items():
        # 1. Held-out 2023 final season (fit strictly on 2022)
        fitted = clone(est)
        fitted.fit(X_train, y_train)
        pred_2023 = fitted.predict(X_test)
        prob_2023 = fitted.predict_proba(X_test)[:, 1]
        m_2023 = compute_metrics(y_test.to_numpy(), pred_2023, prob_2023)
        rows.append({"model": name, "split": "Held-out 2023", "n": len(y_test), **m_2023})

        if name in {"Baseline: Win-% Heuristic", "Logistic Regression", "XGBoost (Optuna-tuned)", "LightGBM (Optuna-tuned)"}:
            holdout_probs[name] = prob_2023

        # 2. Expanding-window 5-fold TimeSeriesSplit across all 948 matches
        m_wf, _, _ = walk_forward_evaluate(est, X_all, y_all, n_splits=5)
        rows.append({"model": name, "split": "Walk-Forward CV (5 folds)", "n": int(len(X_all) * 5 / 6), **m_wf})

    results_df = pd.DataFrame(rows)
    best_params = {
        "logistic_regression": best_lr_params,
        "xgboost": best_xgb_params,
        "lightgbm": best_lgb_params,
    }

    if save_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        feat_df.to_csv(REPORTS_DIR / "clean_train_features.csv", index=False)
        results_df.to_csv(REPORTS_DIR / "phase1_results.csv", index=False)
        (REPORTS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
        plot_calibration_and_comparison(y_test.to_numpy(), holdout_probs, results_df, REPORTS_DIR)

    return {
        "feature_df": feat_df,
        "results_df": results_df,
        "best_params": best_params,
        "holdout_probs": holdout_probs,
    }


if __name__ == "__main__":
    summary = run_phase1_benchmark(save_reports=True)
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 140)
    print("\n=== Phase 1 Benchmark Results ===")
    print(summary["results_df"].to_string(index=False))
    print("\n=== Optuna Best Params (tuned on 2022 TimeSeriesSplit) ===")
    print(json.dumps(summary["best_params"], indent=2))
