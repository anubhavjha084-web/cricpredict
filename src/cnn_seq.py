"""1D Convolutional Neural Network utilities for Crickcast Phase 3.

The module operates on chronological match features (e.g.
``reports/clean_train_features.csv``) or synthetic team-level DataFrames.
We create fixed-length look-back windows per team and train a lightweight
Conv1D model to predict team win probability.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def prepare_sequences(
    df: pd.DataFrame,
    lookback: int = 15,
    feature_cols: List[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a chronological match DataFrame into ``(N, lookback, F)`` sequences.

    Supports both:
    - Synthetic/team-level DataFrames with ``team_id`` and ``winner``.
    - ``reports/clean_train_features.csv`` with ``team1_id`` and ``target``.
    """
    df = df.copy()
    team_col = "team_id" if "team_id" in df.columns else "team1_id"
    target_col = "winner" if "winner" in df.columns else "target"

    df["match_dt"] = pd.to_datetime(df["match_dt"])
    df = df.sort_values([team_col, "match_dt"]).reset_index(drop=True)

    exclude = {
        "team_id", "team1_id", "team2_id", "team1", "team2",
        "match_id", "match id", "match_dt", "season", "year",
        "winner", "target",
    }
    if feature_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c not in exclude]

    X_seq: List[np.ndarray] = []
    y_seq: List[float] = []

    for _, group in df.groupby(team_col):
        feats = np.nan_to_num(group[feature_cols].to_numpy(dtype=np.float32), nan=0.0)
        targets = group[target_col].to_numpy(dtype=np.float32)
        if len(group) <= lookback:
            continue
        for i in range(lookback, len(group)):
            X_seq.append(feats[i - lookback : i])
            y_seq.append(targets[i])

    X = np.stack(X_seq) if X_seq else np.empty((0, lookback, len(feature_cols)), dtype=np.float32)
    y = np.array(y_seq, dtype=np.float32)
    return X, y


class SimpleCNN(nn.Module):
    """Two-layer 1-D CNN followed by global max-pool and a sigmoid head."""

    def __init__(self, num_features: int, embed_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=num_features, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=embed_dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(embed_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) -> (B, F, L)
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.sigmoid(self.fc(x)).squeeze(-1)


def train_cnn(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.001,
    device: str = "cpu",
) -> SimpleCNN:
    """Fit ``SimpleCNN`` on the provided sequences."""
    model = SimpleCNN(num_features=X.shape[2]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
    return model


def predict_cnn(model: SimpleCNN, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Return win-probability predictions for ``X``."""
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X).float().to(device)
        probs = model(xb).cpu().numpy()
    return probs


def run_cnn_pipeline(
    csv_path: str = "reports/clean_train_features.csv",
    lookback: int = 15,
    epochs: int = 20,
) -> Tuple[SimpleCNN, np.ndarray, np.ndarray]:
    """Load data, prepare sequences, train a CNN and return model + data."""
    df = pd.read_csv(csv_path)
    X, y = prepare_sequences(df, lookback=lookback)
    model = train_cnn(X, y, epochs=epochs)
    return model, X, y
