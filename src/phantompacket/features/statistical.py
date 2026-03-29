"""Group D: Statistical features (~15 features).

N-gram language model probabilities, TF-IDF similarity, and edit distance
features. These features require fitting on the training set — they must NOT
be fitted on test data (data leakage prevention).
"""

import math
import hashlib
import io
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Levenshtein import distance as levenshtein_distance

from phantompacket.utils.config import (
    BIGRAM_SMOOTHING,
    EDIT_DISTANCE_SAMPLE_SIZE,
    RANDOM_SEED,
    TFIDF_ANALYZER,
    TFIDF_NGRAM_RANGE,
    TFIDF_SVD_COMPONENTS,
    TRIGRAM_SMOOTHING,
)


# --- Safe deserialization helpers ---

_ALLOWED_MODULES = frozenset({
    "builtins",
    "collections",
    "numpy",
    "numpy.core.multiarray",
    "numpy.core.numeric",
    "numpy.random",
    "numpy.random._pickle",
    "scipy.sparse",
    "scipy.sparse._csr",
    "scipy.sparse._csc",
    "sklearn.decomposition",
    "sklearn.decomposition._truncated_svd",
    "sklearn.feature_extraction.text",
    "sklearn.preprocessing",
    "sklearn.preprocessing._data",
    "sklearn.utils._bunch",
    "phantompacket.features.statistical",
    "copy_reg",
    "_codecs",
})


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only allows known-safe module/class pairs."""

    def find_class(self, module: str, name: str):
        # Allow all classes from explicitly trusted modules
        base_module = module.split(".")[0]
        if module in _ALLOWED_MODULES or base_module in (
            "builtins", "collections", "numpy", "scipy", "sklearn",
            "phantompacket", "copy_reg", "_codecs",
        ):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Blocked untrusted class: {module}.{name}"
        )


def _verify_integrity(path: Path) -> None:
    """Verify SHA-256 integrity of a model file against its sidecar."""
    hash_path = path.with_suffix(".sha256")
    if not hash_path.exists():
        import warnings
        warnings.warn(
            f"No integrity hash found for {path.name}. "
            f"Run training to regenerate model with integrity checks.",
            stacklevel=3,
        )
        return
    expected = hash_path.read_text(encoding="utf-8").strip()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"Integrity check FAILED for {path.name}: "
            f"expected {expected[:16]}..., got {actual[:16]}..."
        )


class CharNgramModel:
    """Character-level n-gram language model trained on real package names."""

    def __init__(self):
        self.bigram_counts: dict[str, Counter] = defaultdict(Counter)
        self.trigram_counts: dict[str, Counter] = defaultdict(Counter)
        self.unigram_counts: Counter = Counter()
        self.vocab_size: int = 0
        self._fitted = False

    def fit(self, names: list[str]) -> "CharNgramModel":
        """Fit character n-gram model on a list of real package names."""
        for name in names:
            padded = f"^{name}$"
            for c in padded:
                self.unigram_counts[c] += 1
            for i in range(len(padded) - 1):
                self.bigram_counts[padded[i]][padded[i + 1]] += 1
            for i in range(len(padded) - 2):
                self.trigram_counts[padded[i : i + 2]][padded[i + 2]] += 1
        self.vocab_size = len(self.unigram_counts)
        self._fitted = True
        return self

    def bigram_log_prob(self, name: str) -> list[float]:
        """Return log probabilities for each bigram in the name."""
        padded = f"^{name}$"
        probs = []
        for i in range(len(padded) - 1):
            context = padded[i]
            char = padded[i + 1]
            count = self.bigram_counts[context][char]
            total = sum(self.bigram_counts[context].values())
            prob = (count + BIGRAM_SMOOTHING) / (total + BIGRAM_SMOOTHING * self.vocab_size)
            probs.append(math.log(prob))
        return probs

    def trigram_log_prob(self, name: str) -> list[float]:
        """Return log probabilities for each trigram in the name."""
        padded = f"^{name}$"
        probs = []
        for i in range(len(padded) - 2):
            context = padded[i : i + 2]
            char = padded[i + 2]
            count = self.trigram_counts[context][char]
            total = sum(self.trigram_counts[context].values())
            prob = (count + TRIGRAM_SMOOTHING) / (total + TRIGRAM_SMOOTHING * self.vocab_size)
            probs.append(math.log(prob))
        return probs

    def save(self, path: Path) -> None:
        """Save model using pickle with SHA-256 integrity sidecar."""
        with open(path, "wb") as f:
            pickle.dump(self, f)
        # Write integrity hash
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".sha256").write_text(digest, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharNgramModel":
        """Load model with integrity verification and restricted unpickling."""
        _verify_integrity(path)
        with open(path, "rb") as f:
            obj = _RestrictedUnpickler(f).load()
        if not isinstance(obj, cls):
            raise TypeError(f"Expected CharNgramModel, got {type(obj).__name__}")
        return obj


class StatisticalFeaturizer:
    """Extracts statistical features. Must be fit on training data before use."""

    def __init__(self):
        self.ngram_model: CharNgramModel | None = None
        self.tfidf_vectorizer = None
        self.svd = None
        self.tfidf_matrix = None
        self.real_name_sample: list[str] = []
        self._fitted = False

    def fit(self, real_names: list[str]) -> "StatisticalFeaturizer":
        """Fit all statistical models on real package names (training set only)."""
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Character n-gram language model
        self.ngram_model = CharNgramModel().fit(real_names)

        # TF-IDF on character n-grams
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer=TFIDF_ANALYZER,
            ngram_range=TFIDF_NGRAM_RANGE,
        )
        tfidf_raw = self.tfidf_vectorizer.fit_transform(real_names)

        # Dimensionality reduction with SVD
        n_components = min(TFIDF_SVD_COMPONENTS, tfidf_raw.shape[1])
        self.svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_SEED)
        self.tfidf_matrix = self.svd.fit_transform(tfidf_raw)

        # Sample real names for edit distance computation
        rng = np.random.RandomState(RANDOM_SEED)
        sample_size = min(EDIT_DISTANCE_SAMPLE_SIZE, len(real_names))
        indices = rng.choice(len(real_names), size=sample_size, replace=False)
        self.real_name_sample = [real_names[i] for i in indices]

        self._fitted = True
        return self

    def extract_features(self, name: str) -> dict[str, float]:
        """Extract statistical features for a single package name."""
        if not self._fitted:
            raise RuntimeError("StatisticalFeaturizer must be fit before extracting features.")

        features = {}

        # N-gram features
        bi_probs = self.ngram_model.bigram_log_prob(name)
        tri_probs = self.ngram_model.trigram_log_prob(name)

        features["avg_bigram_prob"] = np.mean(bi_probs) if bi_probs else 0.0
        features["min_bigram_prob"] = np.min(bi_probs) if bi_probs else 0.0
        features["avg_trigram_prob"] = np.mean(tri_probs) if tri_probs else 0.0
        features["min_trigram_prob"] = np.min(tri_probs) if tri_probs else 0.0

        # Character LM log probability (sum of bigram log probs)
        features["char_lm_log_prob"] = sum(bi_probs)

        # Perplexity
        n = len(bi_probs)
        if n > 0:
            avg_neg_log = -sum(bi_probs) / n
            features["char_lm_perplexity"] = math.exp(avg_neg_log)
        else:
            features["char_lm_perplexity"] = 0.0

        # TF-IDF similarity to real package names
        name_tfidf = self.tfidf_vectorizer.transform([name])
        name_svd = self.svd.transform(name_tfidf)
        similarities = np.dot(self.tfidf_matrix, name_svd.T).flatten()
        features["max_tfidf_similarity"] = float(np.max(similarities)) if len(similarities) > 0 else 0.0
        features["mean_tfidf_similarity"] = float(np.mean(similarities)) if len(similarities) > 0 else 0.0

        # Edit distance features (exclude exact self-match to prevent leakage)
        if self.real_name_sample:
            distances = []
            norm_distances = []
            for rn in self.real_name_sample:
                if rn == name:
                    continue  # skip exact match to prevent train/test leakage
                d = levenshtein_distance(name, rn)
                distances.append(d)
                norm_distances.append(d / max(len(name), len(rn), 1))
            if not distances:
                # Edge case: name matched every sample (shouldn't happen)
                distances = [0]
                norm_distances = [0.0]
            features["min_edit_distance"] = min(distances)
            features["min_normalized_edit_dist"] = min(norm_distances)
            # Mean of top 10 closest
            sorted_dists = sorted(distances)
            features["mean_edit_distance_top10"] = np.mean(sorted_dists[:10])
        else:
            features["min_edit_distance"] = 0.0
            features["min_normalized_edit_dist"] = 0.0
            features["mean_edit_distance_top10"] = 0.0

        return features

    def save(self, path: Path) -> None:
        """Save featurizer using pickle with SHA-256 integrity sidecar."""
        with open(path, "wb") as f:
            pickle.dump(self, f)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".sha256").write_text(digest, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "StatisticalFeaturizer":
        """Load featurizer with integrity verification and restricted unpickling."""
        _verify_integrity(path)
        with open(path, "rb") as f:
            obj = _RestrictedUnpickler(f).load()
        if not isinstance(obj, cls):
            raise TypeError(f"Expected StatisticalFeaturizer, got {type(obj).__name__}")
        return obj
