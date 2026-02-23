"""Feature extraction pipeline — assembles all feature groups.

Handles preprocessing (version stripping, PEP 503 normalization, unicode)
and orchestrates extraction across all 5 feature groups.
"""

import re
import unicodedata

import pandas as pd

from phantompacket.features.composite import extract_composite_features
from phantompacket.features.conventions import extract_convention_features
from phantompacket.features.lexical import extract_lexical_features
from phantompacket.features.semantic import extract_semantic_features
from phantompacket.features.statistical import StatisticalFeaturizer
from phantompacket.utils.config import MAX_NAME_LENGTH, MIN_NAME_LENGTH

# Version specifier pattern (e.g., ==1.0, >=2.3, ~=1.0)
_VERSION_SPEC_RE = re.compile(r"\s*[><=!~]+\s*[\d].*$")

# Extra markers (e.g., [extra1,extra2])
_EXTRAS_RE = re.compile(r"\[.*?\]")


def preprocess_name(name: str) -> str | None:
    """Clean and normalize a package name before feature extraction.

    Returns None if the name should be skipped (too short/long, invalid).
    """
    if not isinstance(name, str):
        return None

    # Strip whitespace
    name = name.strip()

    # Remove version specifiers (==, >=, ~=, etc.)
    name = _VERSION_SPEC_RE.sub("", name)

    # Remove extras markers [...]
    name = _EXTRAS_RE.sub("", name)

    # Unicode normalization
    name = unicodedata.normalize("NFKC", name)

    # Strip whitespace again after cleaning
    name = name.strip()

    # Length validation
    if len(name) < MIN_NAME_LENGTH or len(name) > MAX_NAME_LENGTH:
        return None

    return name


def extract_features_single(
    name: str,
    statistical_featurizer: StatisticalFeaturizer | None = None,
) -> dict[str, float] | None:
    """Extract all features for a single package name.

    Args:
        name: Raw package name string.
        statistical_featurizer: Fitted StatisticalFeaturizer for Group D features.
            If None, statistical features are skipped.

    Returns:
        Feature dictionary, or None if the name is invalid.
    """
    clean = preprocess_name(name)
    if clean is None:
        return None

    # Groups A-C (no fitting required)
    features = {}
    features.update(extract_lexical_features(clean))
    features.update(extract_convention_features(clean))
    features.update(extract_semantic_features(clean))

    # Group D (requires fitted model)
    if statistical_featurizer is not None:
        features.update(statistical_featurizer.extract_features(clean))

    # Group E (composite — depends on A-D)
    features.update(extract_composite_features(features))

    return features


def extract_features_batch(
    names: list[str],
    labels: list[int] | None = None,
    ecosystems: list[str] | None = None,
    statistical_featurizer: StatisticalFeaturizer | None = None,
) -> pd.DataFrame:
    """Extract features for a batch of package names.

    Args:
        names: List of raw package name strings.
        labels: Optional list of labels (1=hallucinated, 0=real).
        ecosystems: Optional list of ecosystem identifiers (pypi/npm).
        statistical_featurizer: Fitted StatisticalFeaturizer for Group D features.

    Returns:
        DataFrame with one row per valid name and columns for each feature.
    """
    rows = []
    valid_indices = []

    for i, name in enumerate(names):
        feats = extract_features_single(name, statistical_featurizer)
        if feats is not None:
            feats["name"] = preprocess_name(name)
            rows.append(feats)
            valid_indices.append(i)

    df = pd.DataFrame(rows)

    if labels is not None:
        df["label"] = [labels[i] for i in valid_indices]

    if ecosystems is not None:
        df["ecosystem"] = [ecosystems[i] for i in valid_indices]

    return df
