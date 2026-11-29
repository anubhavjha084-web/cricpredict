"""Unit tests for the Streamlit dashboard module."""

from pathlib import Path

import pytest


def test_dashboard_module_importable():
    """The dashboard module should import without launching Streamlit."""
    from src import dashboard
    assert hasattr(dashboard, "main")
    assert hasattr(dashboard, "_load_phase1_results")


def test_load_phase1_results():
    """_load_phase1_results should return a DataFrame with expected columns."""
    import pandas as pd
    from src.dashboard import _load_phase1_results

    df = _load_phase1_results()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    # Phase 1 results CSV should have model name and metric columns
    cols = set(df.columns)
    assert "model" in cols or len(cols) >= 3  # at least model + some metrics


def test_reports_directory_exists():
    """The reports directory referenced by the dashboard should exist."""
    from src.dashboard import REPORTS
    assert REPORTS.is_dir(), f"Reports directory not found: {REPORTS}"
