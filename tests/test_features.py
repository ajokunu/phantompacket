"""Unit tests for feature extraction modules."""

import pytest
from phantompacket.features.lexical import (
    char_entropy,
    digit_ratio,
    extract_lexical_features,
    max_char_run,
    n_hyphens,
    name_length,
    vowel_consonant_ratio,
)
from phantompacket.features.conventions import (
    extract_convention_features,
    is_scoped_npm,
    is_valid_npm_name,
    is_valid_pypi_name,
    n_segments,
)
from phantompacket.features.semantic import (
    extract_semantic_features,
    valid_word_ratio,
    n_words_segmented,
    contains_unicode,
)
from phantompacket.features.composite import extract_composite_features


class TestLexicalFeatures:
    def test_name_length(self):
        assert name_length("flask") == 5
        assert name_length("") == 0
        assert name_length("a") == 1

    def test_char_entropy_uniform_low(self):
        """Repeated chars should have low entropy."""
        assert char_entropy("aaaa") < char_entropy("abcd")

    def test_char_entropy_empty(self):
        assert char_entropy("") == 0.0

    def test_digit_ratio(self):
        assert digit_ratio("abc123") == pytest.approx(0.5)
        assert digit_ratio("abcdef") == 0.0
        assert digit_ratio("") == 0.0

    def test_vowel_consonant_ratio(self):
        # "aei" = 3 vowels, 0 consonants
        assert vowel_consonant_ratio("aei") == 0.0  # No consonants
        # "bcd" = 0 vowels, 3 consonants
        assert vowel_consonant_ratio("bcd") == 0.0
        # "abc" = 1 vowel (a), 2 consonants (b, c)
        assert vowel_consonant_ratio("abc") == pytest.approx(0.5)

    def test_max_char_run(self):
        assert max_char_run("aabbb") == 3
        assert max_char_run("abcde") == 1
        assert max_char_run("") == 0

    def test_n_hyphens(self):
        assert n_hyphens("flask-restful") == 1
        assert n_hyphens("no-hyphens-here") == 2
        assert n_hyphens("nohyphens") == 0

    def test_extract_all_lexical(self):
        features = extract_lexical_features("flask-restful")
        assert "name_length" in features
        assert "char_entropy" in features
        assert features["name_length"] == 14
        assert features["n_hyphens"] == 1

    def test_empty_string(self):
        features = extract_lexical_features("")
        assert features["name_length"] == 0
        assert features["char_entropy"] == 0.0

    def test_single_char(self):
        features = extract_lexical_features("a")
        assert features["name_length"] == 1


class TestConventionFeatures:
    def test_valid_pypi_name(self):
        assert is_valid_pypi_name("flask") is True
        assert is_valid_pypi_name("Flask-RESTful") is True
        assert is_valid_pypi_name("") is False
        assert is_valid_pypi_name("@scope/pkg") is False

    def test_valid_npm_name(self):
        assert is_valid_npm_name("express") is True
        assert is_valid_npm_name("@types/node") is True
        assert is_valid_npm_name("Express") is False  # npm names are lowercase

    def test_scoped_npm(self):
        assert is_scoped_npm("@types/node") is True
        assert is_scoped_npm("express") is False

    def test_n_segments(self):
        assert n_segments("flask-restful") == 2
        assert n_segments("a.b.c") == 3
        assert n_segments("simple") == 1

    def test_extract_all_conventions(self):
        features = extract_convention_features("flask-restful")
        assert "is_valid_pypi_name" in features
        assert "n_segments" in features


class TestSemanticFeatures:
    def test_valid_word_ratio_real_pkg(self):
        """Real package with real words should have high ratio."""
        ratio = valid_word_ratio("json-parser")
        assert ratio > 0.5

    def test_valid_word_ratio_gibberish(self):
        """Gibberish should have low ratio."""
        ratio = valid_word_ratio("xkjf-qwzp")
        assert ratio < valid_word_ratio("json-parser")

    def test_n_words_segmented(self):
        count = n_words_segmented("flask-restful")
        assert count >= 2

    def test_contains_unicode(self):
        assert contains_unicode("flask") is False
        assert contains_unicode("fl\u00e4sk") is True

    def test_extract_all_semantic(self):
        features = extract_semantic_features("flask-restful")
        assert "valid_word_ratio" in features
        assert "n_valid_words" in features


class TestCompositeFeatures:
    def test_composite_requires_base_features(self):
        """Composite features should work with partial base features."""
        base = {
            "name_length": 10,
            "char_entropy": 2.5,
            "valid_word_ratio": 0.8,
            "mean_tfidf_similarity": 0.5,
            "is_valid_pypi_name": 1,
            "is_valid_npm_name": 0,
            "min_normalized_edit_dist": 0.3,
            "char_lm_perplexity": 50.0,
            "all_words_valid": 1,
            "avg_segment_length": 5.0,
            "std_word_length": 1.0,
            "max_tfidf_similarity": 0.7,
        }
        features = extract_composite_features(base)
        assert "plausibility_score" in features
        assert "novelty_score" in features
        assert 0 <= features["plausibility_score"] <= 1

    def test_composite_with_missing_keys(self):
        """Should use defaults for missing keys."""
        features = extract_composite_features({})
        assert "plausibility_score" in features
