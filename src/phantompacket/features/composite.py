"""Group E: Composite features (~10 features).

Higher-order features derived from combinations of Groups A-D.
These capture interaction effects between feature groups.
"""

import math


def plausibility_score(features: dict[str, float]) -> float:
    """Combined score of how 'plausible' a name looks as a real package.

    Higher = more plausible (likely real).
    Combines valid word ratio, TF-IDF similarity, and naming convention signals.
    """
    vwr = features.get("valid_word_ratio", 0.0)
    tfidf = features.get("mean_tfidf_similarity", 0.0)
    pypi_valid = features.get("is_valid_pypi_name", 0.0)
    npm_valid = features.get("is_valid_npm_name", 0.0)
    convention = max(pypi_valid, npm_valid)
    return (0.4 * vwr) + (0.4 * tfidf) + (0.2 * convention)


def novelty_score(features: dict[str, float]) -> float:
    """How 'novel' or unusual a name is relative to known packages.

    Higher = more novel (likely hallucinated).
    Based on edit distance and n-gram model perplexity.
    """
    min_edit = features.get("min_normalized_edit_dist", 1.0)
    perplexity = features.get("char_lm_perplexity", 0.0)
    # Normalize perplexity to [0, 1] range using sigmoid-like transform
    norm_perp = 1.0 - 1.0 / (1.0 + perplexity / 100.0)
    return (0.5 * min_edit) + (0.5 * norm_perp)


def entropy_per_char(features: dict[str, float]) -> float:
    """Character entropy normalized by name length."""
    length = features.get("name_length", 1)
    entropy = features.get("char_entropy", 0.0)
    return entropy / max(length, 1)


def too_perfect_score(features: dict[str, float]) -> float:
    """Detect names that are 'too perfect' — suspiciously well-formed.

    Hallucinated names from LLMs tend to be very regular and well-structured
    compared to organically created real package names.
    """
    vwr = features.get("valid_word_ratio", 0.0)
    all_valid = features.get("all_words_valid", 0.0)
    avg_seg = features.get("avg_segment_length", 0.0)
    std_seg = features.get("std_word_length", 0.0)

    # Perfect word validity + low variability in segment lengths = suspicious
    regularity = vwr * (1.0 - min(std_seg / 5.0, 1.0))
    return (0.5 * regularity) + (0.3 * all_valid) + (0.2 * (avg_seg > 3 and avg_seg < 10))


def segment_regularity(features: dict[str, float]) -> float:
    """How regular/uniform the segments are in length."""
    std = features.get("std_word_length", 0.0)
    return 1.0 / (1.0 + std)


def length_x_entropy(features: dict[str, float]) -> float:
    """Interaction: name length times character entropy."""
    return features.get("name_length", 0) * features.get("char_entropy", 0.0)


def valid_ratio_x_similarity(features: dict[str, float]) -> float:
    """Interaction: valid word ratio times max TF-IDF similarity."""
    return features.get("valid_word_ratio", 0.0) * features.get("max_tfidf_similarity", 0.0)


def perplexity_x_novelty(features: dict[str, float]) -> float:
    """Interaction: perplexity times novelty score."""
    perp = features.get("char_lm_perplexity", 0.0)
    novelty = novelty_score(features)
    return perp * novelty


def extract_composite_features(all_features: dict[str, float]) -> dict[str, float]:
    """Extract composite features from the combined feature dict of Groups A-D.

    Args:
        all_features: Dictionary containing features from Groups A through D.

    Returns:
        Dictionary of composite features.
    """
    return {
        "plausibility_score": plausibility_score(all_features),
        "novelty_score": novelty_score(all_features),
        "entropy_per_char": entropy_per_char(all_features),
        "too_perfect_score": too_perfect_score(all_features),
        "segment_regularity": segment_regularity(all_features),
        "length_x_entropy": length_x_entropy(all_features),
        "valid_ratio_x_similarity": valid_ratio_x_similarity(all_features),
        "perplexity_x_novelty": perplexity_x_novelty(all_features),
    }
