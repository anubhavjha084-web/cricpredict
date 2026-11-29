"""Graph Neural Network (GNN) player embeddings for Crickcast.

This module builds a bipartite player interaction graph from the batsman
and bowler level CSVs, learns a simple Graph Convolutional Network (GCN), and
provides utilities to obtain per-team aggregated embeddings for a given match.

The implementation is intentionally lightweight to keep training fast on the
available data.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

# PyTorch-Geometric imports – guarded for environments where the package may
# not be installed.
try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv
    _GNN_AVAILABLE = True
except Exception:  # pragma: no cover – import guard
    _GNN_AVAILABLE = False


DEFAULT_BATSMAN_CSV = "data/663e2b548c98c_batsman_level_scorecard.csv"
DEFAULT_BOWLER_CSV = "data/663e2b2c60743_bowler_level_scorecard.csv"


def _require_pyg() -> None:
    if not _GNN_AVAILABLE:
        raise ImportError(
            "torch-geometric is required for the GNN module. Install it via "
            "`pip install torch-geometric`."
        )


def load_player_stats(
    batsman_path: str | os.PathLike = DEFAULT_BATSMAN_CSV,
    bowler_path: str | os.PathLike = DEFAULT_BOWLER_CSV,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw batsman and bowler scorecard CSVs."""
    batsman_df = pd.read_csv(batsman_path)
    bowler_df = pd.read_csv(bowler_path)
    return batsman_df, bowler_df


def build_interaction_graph(
    batsman_df: pd.DataFrame,
    bowler_df: pd.DataFrame,
) -> Data:
    """Construct a player-interaction graph from batsman and bowler scorecards.

    Nodes: unique player IDs (batsmen and bowlers).
    Edges: batsman -> bowler interactions where ``bowler_id`` is recorded
           in ``batsman_df`` (e.g., dismissal matchups).
    Edge attributes: ``[runs, wicket_count]``.
    """
    _require_pyg()

    bat = batsman_df.copy()
    bowl = bowler_df.copy()

    # Keep only rows with valid batsman_id and bowler_id for interaction edges.
    edges = bat.dropna(subset=["batsman_id", "bowler_id"]).copy()
    edges["batsman_id"] = edges["batsman_id"].astype(int)
    edges["bowler_id"] = edges["bowler_id"].astype(int)

    # Bring in match-level wicket_count for that bowler if available.
    if "match id" in edges.columns and "match id" in bowl.columns and "wicket_count" in bowl.columns:
        bowl_agg = (
            bowl.dropna(subset=["bowler_id"])
            .assign(bowler_id=lambda d: d["bowler_id"].astype(int))
            .groupby(["match id", "bowler_id"], as_index=False)["wicket_count"]
            .sum()
        )
        edges = edges.merge(bowl_agg, on=["match id", "bowler_id"], how="left")
    else:
        edges["wicket_count"] = 1.0

    edges["runs"] = pd.to_numeric(edges.get("runs", 0.0), errors="coerce").fillna(0.0)
    edges["wicket_count"] = pd.to_numeric(edges["wicket_count"], errors="coerce").fillna(1.0)

    # Unified sorted player vocabulary.
    all_players = sorted(
        set(bat["batsman_id"].dropna().astype(int).tolist())
        | set(bowl["bowler_id"].dropna().astype(int).tolist())
    )
    player_to_idx = {pid: i for i, pid in enumerate(all_players)}

    src = edges["batsman_id"].map(player_to_idx).to_numpy(dtype=np.int64)
    dst = edges["bowler_id"].map(player_to_idx).to_numpy(dtype=np.int64)

    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    edge_attr = torch.tensor(
        edges[["runs", "wicket_count"]].to_numpy(dtype=np.float32),
        dtype=torch.float32,
    )

    data = Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(all_players))
    data.player_ids = all_players
    return data


class PlayerGCN(nn.Module):
    """Simple two-layer GCN that produces a dense embedding per player."""

    def __init__(self, input_dim: int = 2, hidden_dim: int = 32, embed_dim: int = 16):
        super().__init__()
        _require_pyg()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, embed_dim)
        self.activation = nn.ReLU()

    def forward(self, data: Data) -> torch.Tensor:
        # Aggregate incident edge attributes into initial node features.
        node_feat = torch.zeros(
            (data.num_nodes, data.edge_attr.shape[1]),
            dtype=torch.float32,
            device=data.edge_index.device,
        )
        if data.edge_index.numel() > 0:
            node_feat.index_add_(0, data.edge_index[0], data.edge_attr)
            node_feat.index_add_(0, data.edge_index[1], data.edge_attr)
        h = self.activation(self.conv1(node_feat, data.edge_index))
        h = self.activation(self.conv2(h, data.edge_index))
        return h  # shape [N, embed_dim]


def train_gcn(
    data: Data,
    epochs: int = 100,
    lr: float = 0.01,
    device: str = "cpu",
) -> PlayerGCN:
    """Train the GCN via edge-attribute (runs) reconstruction."""
    model = PlayerGCN(input_dim=data.edge_attr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    data = data.to(device)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        embeddings = model(data)
        src, dst = data.edge_index
        pred = (embeddings[src] * embeddings[dst]).sum(dim=1)
        loss = criterion(pred, data.edge_attr[:, 0])
        loss.backward()
        optimizer.step()
    return model


def get_player_embeddings(model: PlayerGCN, data: Data) -> pd.DataFrame:
    """Return a DataFrame mapping ``player_id`` -> ``embedding`` (1D numpy array)."""
    model.eval()
    with torch.no_grad():
        embed_tensor = model(data)
    embed_np = embed_tensor.cpu().numpy()
    player_ids = getattr(data, "player_ids", list(range(data.num_nodes)))
    return pd.DataFrame({"player_id": player_ids, "embedding": list(embed_np)})


def get_team_embeddings(
    match_id: int,
    team_players: List[int],
    player_embed_df: pd.DataFrame,
) -> np.ndarray:
    """Aggregate player embeddings for a team in a match by mean pooling."""
    lookup = player_embed_df.set_index("player_id")["embedding"]
    valid = [pid for pid in team_players if pid in lookup.index]
    if not valid:
        embed_dim = len(player_embed_df.iloc[0]["embedding"])
        return np.zeros(embed_dim, dtype=np.float32)
    arr = np.stack(lookup.loc[valid].tolist(), axis=0)
    return arr.mean(axis=0)


def run_gnn_pipeline(
    batsman_csv: str = DEFAULT_BATSMAN_CSV,
    bowler_csv: str = DEFAULT_BOWLER_CSV,
    epochs: int = 100,
) -> pd.DataFrame:
    """Train GCN end-to-end and return a DataFrame of player embeddings."""
    bat_df, bowl_df = load_player_stats(batsman_csv, bowler_csv)
    graph = build_interaction_graph(bat_df, bowl_df)
    model = train_gcn(graph, epochs=epochs)
    return get_player_embeddings(model, graph)
