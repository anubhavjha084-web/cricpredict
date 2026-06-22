# Crickcast & Cricpredict

A comprehensive repository for Cricket Match Analytics & Predictions (`Crickcast`) along with Financial Option Pricing Simulations (`assignment_5`).

---

## 📋 Project Overview

This repository contains two core components:
1. **Cricket Analytics & Prediction (`Crikcast.ipynb`)**: 
   An in-depth analysis and modeling workspace utilizing rich datasets covering matches, batsmen, and bowler scorecards to extract insights and build predictive features for cricket matches.
2. **Financial Options Pricing (`assignment_5`)**: 
   A simulation engine utilizing the Euler-Maruyama method to model Geometric Brownian Motion (GBM) paths and price various financial derivatives (European, Asian, and Lookback options).

---

## 📊 Datasets Included

The project incorporates several detailed cricket datasets (in CSV format) to facilitate match analysis:

*   **Match Level Scorecard (`664389efa0868_match_level_scorecard.csv`)**: Detailed attributes of cricket matches including dates, venues, teams, winner, toss details, and historical statistics.
*   **Batsman Level Scorecard (`663e2b548c98c_batsman_level_scorecard.csv`)**: Performance metrics for individual batsmen (runs scored, balls faced, strike rates, boundaries, etc.).
*   **Bowler Level Scorecard (`663e2b2c60743_bowler_level_scorecard.csv`)**: Bowling metrics (overs bowled, runs conceded, wickets taken, economy rates, etc.).
*   **Train/Test Data with Sample Features**:
    *   `663e2b6d54457_train_data_with_samplefeatures.csv`
    *   `6644a1e287df6_test_data_with_samplefeatures.csv`
*   **Additional Helpers**:
    *   `File_1.csv`
    *   `File2.csv`

---

## 🔍 Code Walkthrough

### 1. Cricket Analytics (`Crikcast.ipynb`)
This Jupyter notebook performs exploratory data analysis (EDA), data cleaning, and feature engineering.
*   **Libraries used**: `numpy`, `pandas`, `matplotlib`, `seaborn`, and `plotly` for interactive visualizations.
*   **Key Operations**:
    *   Loading match, batsman, and bowler scorecard data.
    *   Visualizing relationships between team metrics (e.g., win percentages, average runs per venue, toss impact).
    *   Building historical features to predict future match outcomes.

### 2. Options Pricing Simulation (`assignment_5`)
A Jupyter notebook focused on quantitative finance:
*   **Simulation**: Uses Euler-Maruyama scheme to simulate **Geometric Brownian Motion (GBM)** paths.
*   **Option Pricing Models implemented**:
    *   **European Call Option**: Pricing based on discounted terminal values.
    *   **Arithmetic Asian Call Option**: Pricing based on the arithmetic average of the path.
    *   **Geometric Asian Call Option**: Pricing based on the geometric average of the path.
    *   **Lookback Call Option (Floating Strike)**: Payoff based on terminal price minus the minimum price achieved during the path.
*   **Visualization**: Plots simulated asset price trajectories.

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed, along with the required libraries:
```bash
pip install numpy pandas matplotlib seaborn plotly notebook
```

### Running the Notebooks
Launch Jupyter Notebook to view and execute the analysis:
```bash
jupyter notebook
```
*   Open `Crikcast.ipynb` for the cricket analysis.
*   Open `assignment_5` for the options pricing simulator.

---

## 🛠️ Git Configuration
A `.gitignore` file is included in this repository to prevent tracking of unnecessary python cache files (`__pycache__`) and local Jupyter notebook checkpoints (`.ipynb_checkpoints`).