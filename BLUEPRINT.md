# Crickcast Project Blueprint 🗺️

> **A phase-by-phase breakdown of what we are building in Crickcast, how each piece fits together, and why it matters.**

---

## High-Level Vision

Crickcast predicts the outcome of T20/ODI cricket matches (`team1` vs `team2`) using pre-match historical data (~950 matches, 2021–2023). Rather than stopping at a single Jupyter notebook, the project is structured into four progressive phases that take it from **bug-free, leak-free baselines** to **explainable analytics**, **deep-learning architectures**, and **production deployment**.

| Phase | Focus | Status |
|---|---|---|
| **Phase 1** | Data Integrity, Leak-Free Feature Pipeline & Tuned Baselines | ✅ Complete |
| **Phase 2** | EDA, Elo Ratings, SHAP Explainability, SQL Portfolio & Dashboard | ✅ Complete |
| **Phase 3** | Deep Learning (GNN / 1D CNN), Ensemble Stacking & Ablations | ✅ Complete |
| **Phase 4** | FastAPI Serving & Technical Write-Up | 📋 Planned |

---

## Phase 1: Foundation, Bug Fixes & Honest Baselines ✅

### What We Did
1. **Audited & Fixed 6 Bugs from `Crikcast.ipynb`** (`src/features.py`)
   - Fixed `teamAvgRunsLastn` reading `inning1_runs` even when the queried team batted second.
   - Fixed `teamAvgStrikeRateLastn` copying runs instead of computing `(runs / balls) * 100`.
   - Fixed `team_avg_wickets_last15` calling `avg_economy_last_n` for both teams.
   - Fixed `won_last_game_at_ground` ignoring `ground_id`.
   - Fixed inconsistent `.loc` / `.iloc` indexing on submission DataFrames.
   - Replaced LightGBM-only `min_split_gain` with XGBoost's `gamma`.
2. **Built a Causal Feature Pipeline (`src/features.py` — `HistoricalLookup`)**
   - Engineered 32 pre-match features across 6 categories: pre-match context, team batting form, team bowling form, top-player strength, win-% & head-to-head, and venue context.
   - Strictly restricted every calculation to matches played **before** the target match date.
3. **Established Temporal Validation & Benchmarks (`src/modeling.py`)**
   - Split data chronologically: 2022 (`n=503`) for training/Optuna tuning and 2023 (`n=445`) as a held-out test set, plus 5-fold expanding-window `TimeSeriesSplit` cross-validation.
   - Evaluated 4 simple baselines (Always Team 1, Toss Winner, Chasing Team, Win-% Heuristic) alongside Logistic Regression, Optuna-tuned XGBoost (56.2% accuracy, 0.597 ROC AUC on holdout), and LightGBM.
   - Tracked Log Loss, Brier Score, and calibration curves (`reports/calibration_curves.png`).
4. **Added Reproducible Notebooks & Unit Tests**
   - `notebooks/01_feature_engineering_and_audit.ipynb` & `notebooks/02_baselines_and_phase1_modeling.ipynb`
   - `tests/test_features.py` (4 unit tests verifying bug fixes and zero future leakage).

### Why It Is Important
- **Eliminates Data Leakage:** Random train/test splits in sports data leak future form into past matches and artificially inflate accuracy. Temporal validation gives an honest measure of real-world performance.
- **Proves Real Lift Over Coin Flips:** Cricket is inherently noisy; comparing against simple heuristics (toss winner ~50.3%, chasing ~51.9%) proves the ~5 percentage-point lift from gradient boosting is genuine.
- **Calibration Matters for Decision-Making:** Accuracy alone hides overconfident predictions. Brier score and calibration curves verify that a predicted 65% win probability actually corresponds to ~65% wins.
- **Engineering Rigor:** Moving code out of a monolithic notebook into `src/` with `pytest` tests makes the pipeline reproducible and safe to extend.

---

## Phase 2: Analytics, Interpretability & Interactive Tooling ✅

### What We Did
1. **Exploratory Data Analysis (`notebooks/03_eda.ipynb`)**
   - Statistical test (binomial test) on whether winning the toss affects match outcomes.
   - Venue-level chase-win rate analysis across grounds with ≥ 5 matches.
   - Univariate Pearson correlations and winner-vs-loser feature distributions.
2. **Causal Elo Rating System (`src/elo.py`, `tests/test_elo.py`)**
   - Implemented `EloSystem` and `build_elo_features()` to compute pre-match `elo_team1`, `elo_team2`, `elo_diff`, and `elo_win_prob_team1`.
   - Added `tune_elo_k()` to grid-search the optimal K-factor by minimizing log loss after a burn-in window.
3. **SHAP Model Explainability (`notebooks/04_shap_explainability.ipynb`)**
   - Applied `shap.TreeExplainer` to the Optuna-tuned XGBoost model.
   - Generated beeswarm summary, mean `|SHAP|` bar, and top-5 dependence plots.
4. **SQL Window-Function Feature Engineering (`src/sql_features.py`, `notebooks/05_sql_features.ipynb`, `tests/test_sql_features.py`)**
   - Loaded raw CSVs into an in-memory SQLite database.
   - Re-implemented rolling batting/win stats, head-to-head aggregations, and venue analytics using CTEs, `UNION ALL`, `GROUP BY + HAVING`, and `WINDOW ... ROWS BETWEEN n PRECEDING AND 1 PRECEDING`.
5. **Interactive Streamlit Dashboard (`src/dashboard.py`, `tests/test_dashboard.py`)**
   - Built a 3-tab web app displaying Model Comparison metrics/charts, Elo Rating curves, and EDA + SHAP highlights from `reports/`.

### Why It Is Important
- **Domain Storytelling:** Technical reviewers and interviewers want to know *why* a model works and *what* the data says about cricket (e.g., toss alone is weak, venue chase bias varies, recent win-% and runs ratio dominate SHAP).
- **Stronger Domain Signal (Elo):** Rolling windows treat all wins equally; Elo naturally weights upsets more heavily than expected wins and adjusts dynamically over time.
- **SQL Portfolio Proof:** Data science and analytics roles heavily test SQL window functions. Showing exact parity between Python rolling logic and causal SQL `ROWS BETWEEN` windows demonstrates production-ready data skills.
- **Stakeholder Accessibility:** A Streamlit dashboard turns static notebooks and CSVs into a visual tool anyone can explore without running code.

---

## Phase 3: Deep Learning, Stacking & Ablation Studies ✅

### What We Did
1. **Graph Neural Network (GNN) Player Embeddings (`src/gnn.py`, `tests/test_gnn.py`)**
   - Built a player-interaction graph from `batsman_level_scorecard.csv` and `bowler_level_scorecard.csv` using PyTorch Geometric (`Data`, `GCNConv`).
   - Trained a 2-layer `PlayerGCN` to learn 16-dim player embeddings and mean-pooled team embedding differences (`gnn_diff_*`).
2. **1D CNN Over Match Sequences (`src/cnn_seq.py`, `tests/test_cnn_seq.py`)**
   - Built `prepare_sequences()` to create 15-match chronological look-back tensors per team and trained `SimpleCNN` (`Conv1d` + `AdaptiveMaxPool1d`) to emit `cnn_pred`.
3. **Ensemble Stacking (`src/stacking.py`, `tests/test_stacking.py`)**
   - Combined `XGBClassifier`, `LGBMClassifier`, and scaled `LogisticRegression` (with fold-safe `SimpleImputer`) under a 5-fold `StackingClassifier` meta-learner.
4. **Systematic Ablation Table (`src/ablation.py`, `reports/ablation_table.csv`)**
   - Evaluated incremental feature/model configurations on the 2023 hold-out set (trained on 2022): Full Stacking achieved **56.6% accuracy**, **0.6761 log loss**, **0.2416 Brier**, and **0.6163 ROC AUC**.

### Why It Is Important
- **Beyond Tabular Aggregates:** Hand-crafted rolling averages compress away matchup dynamics (e.g., a team's batters struggling against left-arm pace) and sequential momentum. GNNs and 1D CNNs test whether representation learning captures extra signal.
- **Disciplined Complexity:** In noisy sports domains, complex deep models often underperform tuned gradient boosting. A rigorous **ablation table** ensures we only keep complexity that genuinely improves out-of-sample log loss and calibration.

---

## Phase 4: Production Serving & Technical Write-Up 📋

### What We Plan to Do
1. **FastAPI Inference Service**
   - Expose a clean REST endpoint (e.g., `POST /predict`) that validates match/team inputs with Pydantic, looks up latest causal features/Elo, and returns calibrated win probabilities.
2. **One-Page Technical Write-Up / Blog Post**
   - Synthesize the full journey: fixing leakage, temporal validation, SHAP insights, SQL parity, and model ablations into a concise portfolio case study.

### Why It Is Important
- **End-to-End Ownership:** Packaging a trained model behind a typed API bridges the gap between offline experimentation and real-world software engineering.
- **Communication & Portfolio Impact:** A crisp write-up makes the project immediately understandable to recruiters, hiring managers, and collaborators in under five minutes.
