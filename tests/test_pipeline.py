"""Integration tests for the feature extraction pipeline."""

import pytest
import pandas as pd

from phantompacket.features.pipeline import (
    extract_features_batch,
    extract_features_single,
    preprocess_name,
)


class TestPreprocessing:
    def test_strip_version_specifier(self):
        assert preprocess_name("flask==2.0") == "flask"
        assert preprocess_name("numpy>=1.21") == "numpy"
        assert preprocess_name("pandas~=1.3.0") == "pandas"

    def test_strip_extras(self):
        assert preprocess_name("requests[security]") == "requests"

    def test_unicode_normalization(self):
        # NFKC normalization
        result = preprocess_name("te\ufb01")  # 'ﬁ' ligature
        assert result is not None

    def test_too_short(self):
        assert preprocess_name("") is None

    def test_too_long(self):
        assert preprocess_name("a" * 501) is None

    def test_whitespace_stripped(self):
        assert preprocess_name("  flask  ") == "flask"


class TestSingleExtraction:
    def test_real_package(self):
        features = extract_features_single("flask")
        assert features is not None
        assert features["name_length"] == 5

    def test_hyphenated_package(self):
        features = extract_features_single("django-rest-framework")
        assert features is not None
        assert features["n_hyphens"] == 2

    def test_invalid_name(self):
        features = extract_features_single("")
        assert features is None

    def test_version_stripped(self):
        features = extract_features_single("flask==2.0")
        assert features is not None
        assert features["name_length"] == 5  # "flask" not "flask==2.0"


class TestBatchExtraction:
    def test_batch(self):
        names = ["flask", "numpy", "invalid-" * 100, "pandas"]
        df = extract_features_batch(names)
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 3  # Most should be valid
        assert "name_length" in df.columns

    def test_batch_with_labels(self):
        names = ["flask", "xkjfqwzp"]
        labels = [0, 1]
        df = extract_features_batch(names, labels=labels)
        assert "label" in df.columns
        assert list(df["label"]) == [0, 1]

    def test_batch_with_ecosystems(self):
        names = ["flask", "express"]
        ecosystems = ["pypi", "npm"]
        df = extract_features_batch(names, ecosystems=ecosystems)
        assert "ecosystem" in df.columns

    def test_end_to_end_no_crash(self, real_names, hallucinated_names):
        """Smoke test: extract features for all fixture names without crashing."""
        all_names = real_names + hallucinated_names
        labels = [0] * len(real_names) + [1] * len(hallucinated_names)
        df = extract_features_batch(all_names, labels=labels)
        assert len(df) > 0
        assert "label" in df.columns
