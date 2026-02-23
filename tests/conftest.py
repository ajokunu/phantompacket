"""Shared test fixtures for PhantomPacket."""

import pytest
import pandas as pd


@pytest.fixture
def real_names() -> list[str]:
    """Sample of real package names for testing."""
    return [
        "requests",
        "flask",
        "django-rest-framework",
        "numpy",
        "pandas",
        "scikit-learn",
        "pytest",
        "python-dateutil",
        "aws-cdk-lib",
        "react",
        "express",
        "lodash",
        "@types/node",
        "webpack",
        "eslint-plugin-react",
    ]


@pytest.fixture
def hallucinated_names() -> list[str]:
    """Sample of hallucinated/fake package names for testing."""
    return [
        "flask-restful-swagger-3",
        "pydata-toolkit",
        "node-quick-logger",
        "react-smart-table-pro",
        "django-autoserializer",
        "xkjf-qwzp",
        "bnmvxz",
        "py-neuralnexus",
        "npm-fastsync-utils",
        "data-wizardlib",
        "quickml-helper",
        "serverpulse-monitor",
        "pyauto-config-gen",
        "react-formify-hooks",
        "deeplearn-quickstart",
    ]


@pytest.fixture
def sample_features_df(real_names, hallucinated_names) -> pd.DataFrame:
    """Small DataFrame with features for testing model code."""
    import numpy as np
    np.random.seed(42)
    n = len(real_names) + len(hallucinated_names)
    return pd.DataFrame({
        "name_length": np.random.randint(3, 30, n),
        "char_entropy": np.random.uniform(1.0, 4.0, n),
        "digit_ratio": np.random.uniform(0, 0.3, n),
        "valid_word_ratio": np.random.uniform(0.2, 1.0, n),
        "label": [0] * len(real_names) + [1] * len(hallucinated_names),
    })
