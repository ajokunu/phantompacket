"""Regression tests — assert minimum performance thresholds.

These tests require trained models and processed data to exist.
They are meant to be run after training, not during development.
Mark with pytest.mark.slow to skip in CI fast runs.
"""

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from phantompacket.utils.config import MODELS_DIR, PROCESSED_DIR

_META_COLS = {"name", "label", "ecosystem", "source"}

# Minimum performance thresholds
MIN_F1 = 0.80
MIN_ROC_AUC = 0.85


def _get_feature_cols(df):
    return [c for c in df.columns if c not in _META_COLS]


@pytest.mark.slow
class TestPerformanceThresholds:
    """These tests verify that trained models meet minimum performance bars."""

    @pytest.fixture
    def test_data(self):
        import pandas as pd
        path = PROCESSED_DIR / "test.parquet"
        if not path.exists():
            pytest.skip("Test data not available (run training pipeline first)")
        return pd.read_parquet(path)

    @pytest.fixture
    def best_model(self):
        path = MODELS_DIR / "xgboost.pkl"
        if not path.exists():
            pytest.skip("Trained model not available (run training pipeline first)")
        # Verify integrity if sidecar exists
        hash_path = path.with_suffix(".sha256")
        if hash_path.exists():
            expected = hash_path.read_text(encoding="utf-8").strip()
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual == expected, f"Model integrity check failed for {path.name}"
        with open(path, "rb") as f:
            return pickle.load(f)

    def test_f1_threshold(self, best_model, test_data):
        """Assert F1 >= 0.80 on the test set."""
        feature_cols = _get_feature_cols(test_data)
        X = test_data[feature_cols].values
        y_true = test_data["label"].values
        y_pred = best_model.predict(X)
        f1 = f1_score(y_true, y_pred)
        assert f1 >= MIN_F1, f"F1 score {f1:.4f} below threshold {MIN_F1}"

    def test_roc_auc_threshold(self, best_model, test_data):
        """Assert ROC-AUC >= 0.85 on the test set."""
        feature_cols = _get_feature_cols(test_data)
        X = test_data[feature_cols].values
        y_true = test_data["label"].values
        y_prob = best_model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y_true, y_prob)
        assert auc >= MIN_ROC_AUC, f"ROC-AUC {auc:.4f} below threshold {MIN_ROC_AUC}"

    def test_reproducibility(self, best_model, test_data):
        """Same model + same data = identical predictions."""
        feature_cols = _get_feature_cols(test_data)
        X = test_data[feature_cols].values
        pred1 = best_model.predict(X)
        pred2 = best_model.predict(X)
        np.testing.assert_array_equal(pred1, pred2, "Predictions are not deterministic")
