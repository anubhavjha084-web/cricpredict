"""Streamlit dashboard for Crickcast Phase 2.

Launch with:
    streamlit run src/dashboard.py

Displays Phase 1 model comparison, Elo rating curves, and EDA highlights
using the pre-generated CSV / PNG artifacts in reports/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parent.parent / "reports"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load_phase1_results() -> pd.DataFrame:
    """Load the Phase 1 model comparison table."""
    return pd.read_csv(REPORTS / "phase1_results.csv")


def main() -> None:
    """Entry point for the Streamlit app."""
    import streamlit as st

    st.set_page_config(page_title="Crickcast Dashboard", layout="wide")
    st.title("🏏 Crickcast — Cricket Match Outcome Predictor")
    st.markdown("---")

    # --- Tab layout ---------------------------------------------------------
    tab1, tab2, tab3 = st.tabs([
        "📊 Model Comparison", "📈 Elo Ratings", "🔍 EDA Highlights"
    ])

    # --- Tab 1: Phase 1 Results ---------------------------------------------
    with tab1:
        st.header("Phase 1 Model Comparison (2023 Holdout)")

        results = _load_phase1_results()
        st.dataframe(results.style.highlight_max(
            subset=["accuracy", "roc_auc"], color="#c8e6c9"
        ).highlight_min(
            subset=["log_loss", "brier_score"], color="#c8e6c9"
        ), use_container_width=True)

        img_path = REPORTS / "phase1_model_comparison.png"
        if img_path.exists():
            st.image(str(img_path), caption="Model Comparison Bar Chart")

        cal_path = REPORTS / "calibration_curves.png"
        if cal_path.exists():
            st.image(str(cal_path), caption="Calibration Curves")

    # --- Tab 2: Elo Ratings -------------------------------------------------
    with tab2:
        st.header("Elo Rating System")
        st.markdown(
            "Causal Elo ratings built from scratch — each rating uses only "
            "results *before* the current match."
        )

        elo_path = REPORTS / "elo_ratings.png"
        if elo_path.exists():
            st.image(str(elo_path), caption="Team Elo Ratings Over Time")
        else:
            st.info(
                "Run notebook `03_eda.ipynb` to generate the Elo rating chart."
            )

    # --- Tab 3: EDA Highlights ----------------------------------------------
    with tab3:
        st.header("Exploratory Data Analysis Highlights")

        col1, col2 = st.columns(2)
        with col1:
            toss_path = REPORTS / "eda_toss.png"
            if toss_path.exists():
                st.image(str(toss_path), caption="Toss Impact")

            corr_path = REPORTS / "eda_feature_correlation.png"
            if corr_path.exists():
                st.image(str(corr_path), caption="Feature Correlations")

        with col2:
            chase_path = REPORTS / "eda_chase_venue.png"
            if chase_path.exists():
                st.image(str(chase_path), caption="Chase Win Rate by Venue")

            dist_path = REPORTS / "eda_distributions.png"
            if dist_path.exists():
                st.image(str(dist_path), caption="Feature Distributions")

        shap_path = REPORTS / "shap_summary.png"
        if shap_path.exists():
            st.subheader("SHAP Feature Importance")
            st.image(str(shap_path), caption="SHAP Summary Plot")

    # --- Sidebar ------------------------------------------------------------
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "**Crickcast** predicts T20/ODI match outcomes using "
        "leak-free temporal features, Optuna-tuned gradient boosting, "
        "and Elo ratings."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("Phase 2 Dashboard • Built with Streamlit")


if __name__ == "__main__":
    main()
