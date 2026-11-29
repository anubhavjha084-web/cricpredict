"""Streamlit dashboard for Crickcast match outcome prediction.

Run from project root:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"


# ── cached loaders ─────────────────────────────────────────────────────────

@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "clean_train_features.csv")


@st.cache_data
def load_params() -> dict:
    return json.loads((REPORTS_DIR / "best_params.json").read_text())


@st.cache_data
def load_match_history() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "664389efa0868_match_level_scorecard.csv")
    df["match_dt"] = pd.to_datetime(df["match_dt"])
    return df


@st.cache_data
def load_elo_data():
    from src.elo import elo_rating_history, build_elo_features, EloSystem
    df_match = load_match_history()
    hist = elo_rating_history(df_match, k=32)
    elo_df = build_elo_features(df_match, k=32)

    # Build a live EloSystem with all games applied for the predictor page
    elo = EloSystem(k=32)
    for _, row in df_match.sort_values("match_dt").iterrows():
        elo.update(int(row["team1_id"]), int(row["team2_id"]), int(row["winner_id"]))
    return hist, elo_df, elo


@st.cache_resource
def train_model():
    from src.features import FEATURE_COLUMNS
    feat = load_features()
    params = load_params()
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            **params["xgboost"], random_state=42,
            eval_metric="logloss", n_jobs=1,
        )),
    ])
    pipe.fit(feat[FEATURE_COLUMNS], feat["target"])
    return pipe


# ── pages ──────────────────────────────────────────────────────────────────

def page_overview():
    st.header("📊 Project Overview")
    results = pd.read_csv(REPORTS_DIR / "phase1_results.csv")
    holdout = results[results["split"] == "Held-out 2023"]

    best = holdout.loc[holdout["accuracy"].idxmax()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", best["model"].split("(")[0].strip())
    c2.metric("Accuracy", f"{best['accuracy']:.1%}")
    c3.metric("ROC AUC", f"{best['roc_auc']:.3f}")
    c4.metric("Log Loss", f"{best['log_loss']:.4f}")

    st.subheader("Held-out 2023 — All Models")
    st.dataframe(
        holdout[["model", "accuracy", "roc_auc", "log_loss", "brier_score"]].style.format(
            {"accuracy": "{:.1%}", "roc_auc": "{:.3f}", "log_loss": "{:.4f}", "brier_score": "{:.4f}"}
        ),
        use_container_width=True, hide_index=True,
    )

    col_a, col_b = st.columns(2)
    cal_path = REPORTS_DIR / "calibration_curves.png"
    comp_path = REPORTS_DIR / "phase1_model_comparison.png"
    if comp_path.exists():
        col_a.image(str(comp_path), caption="Model Comparison")
    if cal_path.exists():
        col_b.image(str(cal_path), caption="Calibration Curves")


def page_team_form():
    st.header("📈 Team Form — Elo Ratings")
    hist, _, _ = load_elo_data()
    teams = sorted(hist["team"].unique())
    selected = st.multiselect("Select teams to plot", teams, default=teams[:4])

    if selected:
        fig, ax = plt.subplots(figsize=(10, 5))
        for team in selected:
            td = hist[hist["team"] == team]
            ax.plot(td["match_dt"], td["elo"], label=team, alpha=0.8)
        ax.set_xlabel("Date")
        ax.set_ylabel("Elo Rating")
        ax.set_title("Elo Rating Over Time (K = 32)")
        ax.axhline(1500, color="gray", ls="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Current Elo Standings")
    latest = hist.sort_values("match_dt").groupby("team").last().reset_index()
    latest = latest.sort_values("elo", ascending=False)[["team", "elo"]].reset_index(drop=True)
    latest.index += 1
    latest.columns = ["Team", "Elo Rating"]
    st.dataframe(latest.style.format({"Elo Rating": "{:.0f}"}), use_container_width=True)


def page_head_to_head():
    st.header("⚔️ Head-to-Head")
    df = load_match_history()
    teams = sorted(set(df["team1"].tolist() + df["team2"].tolist()))

    c1, c2 = st.columns(2)
    team_a = c1.selectbox("Team A", teams, index=0)
    team_b = c2.selectbox("Team B", teams, index=min(1, len(teams) - 1))

    if team_a == team_b:
        st.warning("Pick two different teams.")
        return

    h2h = df[
        ((df["team1"] == team_a) & (df["team2"] == team_b))
        | ((df["team1"] == team_b) & (df["team2"] == team_a))
    ].sort_values("match_dt")

    if h2h.empty:
        st.info("No head-to-head matches found.")
        return

    wins_a = int((h2h["winner"] == team_a).sum())
    wins_b = int((h2h["winner"] == team_b).sum())
    total = len(h2h)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"{team_a} Wins", wins_a)
    m2.metric("Total Matches", total)
    m3.metric(f"{team_b} Wins", wins_b)

    fig, ax = plt.subplots(figsize=(8, 1.5))
    ax.barh([0], [wins_a / total], color="#2196F3", label=team_a)
    ax.barh([0], [wins_b / total], left=[wins_a / total], color="#FF5722", label=team_b)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.legend(loc="upper center", ncol=2)
    ax.set_title("Win Share")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Match History")
    display_df = h2h[["match_dt", "team1", "team2", "winner", "ground_id"]].copy()
    display_df.columns = ["Date", "Team 1", "Team 2", "Winner", "Ground"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def page_venue_stats():
    st.header("🏟️ Venue Statistics")
    df = load_match_history()

    df["bat_first"] = np.where(
        ((df["team1"] == df["toss winner"]) & (df["toss decision"] == "bat"))
        | ((df["team2"] == df["toss winner"]) & (df["toss decision"] == "field")),
        df["team1"],
        df["team2"],
    )
    df["chase_win"] = (df["winner"] != df["bat_first"]).astype(int)

    venue = (
        df.groupby("ground_id")
        .agg(
            matches=("match id", "count"),
            avg_1st=("inning1_runs", "mean"),
            avg_2nd=("inning2_runs", "mean"),
            chase_rate=("chase_win", "mean"),
        )
        .reset_index()
    )
    venue = venue[venue["matches"] >= 3].sort_values("chase_rate", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    top = venue.head(15)
    axes[0].barh(top["ground_id"].astype(str), top["chase_rate"], color="#4CAF50")
    axes[0].set_xlabel("Chase Win Rate")
    axes[0].set_title("Chase-Friendly Venues (≥ 3 matches)")
    axes[0].axvline(0.5, color="red", ls="--", alpha=0.5)

    axes[1].scatter(venue["avg_1st"], venue["avg_2nd"], s=venue["matches"] * 10, alpha=0.6, c="#2196F3")
    axes[1].plot([100, 250], [100, 250], "k--", alpha=0.3)
    axes[1].set_xlabel("Avg 1st Innings")
    axes[1].set_ylabel("Avg 2nd Innings")
    axes[1].set_title("Venue Scoring Patterns")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        venue.style.format({"avg_1st": "{:.1f}", "avg_2nd": "{:.1f}", "chase_rate": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )


def page_predictor():
    st.header("🔮 Match Predictor")
    from src.features import FEATURE_COLUMNS

    feat = load_features()
    model = train_model()
    _, _, elo = load_elo_data()

    teams = sorted(set(feat["team1"].tolist() + feat["team2"].tolist()))
    c1, c2 = st.columns(2)
    team_a = c1.selectbox("Home / Team 1", teams, index=0, key="pred_a")
    team_b = c2.selectbox("Away / Team 2", teams, index=min(1, len(teams) - 1), key="pred_b")

    if team_a == team_b:
        st.warning("Pick two different teams.")
        return

    # Use the most recent matchup between these teams (or last team1 appearance)
    h2h = feat[(feat["team1"] == team_a) & (feat["team2"] == team_b)]
    if not h2h.empty:
        X_pred = h2h.iloc[[-1]][FEATURE_COLUMNS]
    else:
        fallback = feat[feat["team1"] == team_a]
        if fallback.empty:
            st.info("Not enough data for this matchup.")
            return
        X_pred = fallback.iloc[[-1]][FEATURE_COLUMNS]

    proba = float(model.predict_proba(X_pred)[0, 1])

    # Elo prediction
    df_match = load_match_history()
    id_map = dict(zip(df_match["team1"], df_match["team1_id"]))
    id_map.update(dict(zip(df_match["team2"], df_match["team2_id"])))
    elo_prob = elo.predict(int(id_map.get(team_a, 0)), int(id_map.get(team_b, 0))) if team_a in id_map and team_b in id_map else 0.5

    st.markdown("---")
    r1, r2, r3 = st.columns(3)
    r1.metric(f"🏏 {team_a}", f"{proba:.1%}", help="XGBoost win probability")
    r2.metric("vs", "")
    r3.metric(f"🏏 {team_b}", f"{1 - proba:.1%}")

    e1, e2 = st.columns(2)
    e1.metric(f"Elo → {team_a}", f"{elo_prob:.1%}")
    e2.metric(f"Elo → {team_b}", f"{1 - elo_prob:.1%}")

    fig, ax = plt.subplots(figsize=(8, 1.2))
    ax.barh([0], [proba], color="#2196F3", label=team_a)
    ax.barh([0], [1 - proba], left=[proba], color="#FF5722", label=team_b)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.set_title("XGBoost Win Probability")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Crickcast 🏏", page_icon="🏏", layout="wide")
    st.sidebar.title("🏏 Crickcast")
    page = st.sidebar.radio(
        "Navigate",
        ["📊 Overview", "📈 Team Form", "⚔️ Head-to-Head", "🏟️ Venue Stats", "🔮 Match Predictor"],
    )
    dispatch = {
        "📊 Overview": page_overview,
        "📈 Team Form": page_team_form,
        "⚔️ Head-to-Head": page_head_to_head,
        "🏟️ Venue Stats": page_venue_stats,
        "🔮 Match Predictor": page_predictor,
    }
    dispatch[page]()


if __name__ == "__main__":
    main()
