"""Group C: Semantic/NLP features (~15 features).

Word validity, segmentation quality, and linguistic analysis of package names.
Uses wordninja for segmentation and nltk + custom tech vocab for word validation.
"""

import re
import unicodedata

import wordninja

from phantompacket.utils.config import TECH_VOCAB

# Lazy-loaded word set
_VALID_WORDS: set[str] | None = None


def _get_valid_words() -> set[str]:
    """Load English dictionary words + tech vocabulary. Cached after first call."""
    global _VALID_WORDS
    if _VALID_WORDS is None:
        import nltk

        try:
            from nltk.corpus import words
            word_list = set(w.lower() for w in words.words())
        except LookupError:
            # Download with HTTPS verification (requires nltk>=3.9 for safe downloads)
            nltk.download("words", quiet=True)
            from nltk.corpus import words
            word_list = set(w.lower() for w in words.words())
        if not word_list:
            import warnings
            warnings.warn("NLTK words corpus is empty — semantic features may be degraded")
        _VALID_WORDS = word_list | TECH_VOCAB
    return _VALID_WORDS


def _strip_scope(name: str) -> str:
    """Remove npm scope prefix (@org/) if present."""
    return re.sub(r"^@[^/]+/", "", name)


def _segment_name(name: str) -> list[str]:
    """Split a package name into word segments.

    First splits on delimiters (-, _, .), then uses wordninja on each part.
    """
    clean = _strip_scope(name.lower())
    # Normalize unicode
    clean = unicodedata.normalize("NFKC", clean)
    # Split on common delimiters
    parts = re.split(r"[-_.]", clean)
    words = []
    for part in parts:
        if not part:
            continue
        # If the part is already a known word, keep it
        if part in _get_valid_words():
            words.append(part)
        else:
            # Use wordninja to segment concatenated words
            segmented = wordninja.split(part)
            words.extend(segmented)
    return [w for w in words if w]


def _is_valid_word(word: str) -> bool:
    """Check if a word is in the dictionary or tech vocabulary."""
    return word.lower() in _get_valid_words()


def _is_abbreviation(word: str) -> bool:
    """Heuristic: likely an abbreviation if <=3 chars and all consonants or all caps."""
    if len(word) > 4:
        return False
    vowels = set("aeiou")
    return all(c not in vowels for c in word.lower()) or word.isupper()


def valid_word_ratio(name: str) -> float:
    """Ratio of segmented words that are valid English/tech words."""
    words = _segment_name(name)
    if not words:
        return 0.0
    valid = sum(1 for w in words if _is_valid_word(w))
    return valid / len(words)


def n_valid_words(name: str) -> int:
    words = _segment_name(name)
    return sum(1 for w in words if _is_valid_word(w))


def n_invalid_words(name: str) -> int:
    words = _segment_name(name)
    return sum(1 for w in words if not _is_valid_word(w))


def all_words_valid(name: str) -> bool:
    words = _segment_name(name)
    return len(words) > 0 and all(_is_valid_word(w) for w in words)


def avg_word_length(name: str) -> float:
    words = _segment_name(name)
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def std_word_length(name: str) -> float:
    words = _segment_name(name)
    if len(words) < 2:
        return 0.0
    avg = sum(len(w) for w in words) / len(words)
    variance = sum((len(w) - avg) ** 2 for w in words) / len(words)
    return variance ** 0.5


def abbreviation_ratio(name: str) -> float:
    """Ratio of segmented words that look like abbreviations."""
    words = _segment_name(name)
    if not words:
        return 0.0
    abbrevs = sum(1 for w in words if _is_abbreviation(w))
    return abbrevs / len(words)


def char_coverage_by_valid_words(name: str) -> float:
    """Fraction of the name's characters covered by valid words."""
    clean = _strip_scope(name.lower())
    clean = re.sub(r"[-_.]", "", clean)
    if not clean:
        return 0.0
    words = _segment_name(name)
    valid_chars = sum(len(w) for w in words if _is_valid_word(w))
    return valid_chars / len(clean)


def n_words_segmented(name: str) -> int:
    """Total number of word segments found."""
    return len(_segment_name(name))


def contains_unicode(name: str) -> bool:
    """Check if name contains non-ASCII characters."""
    try:
        name.encode("ascii")
        return False
    except UnicodeEncodeError:
        return True


def extract_semantic_features(name: str) -> dict[str, float]:
    """Extract all semantic/NLP features from a package name."""
    return {
        "valid_word_ratio": valid_word_ratio(name),
        "n_valid_words": n_valid_words(name),
        "n_invalid_words": n_invalid_words(name),
        "all_words_valid": int(all_words_valid(name)),
        "avg_word_length": avg_word_length(name),
        "std_word_length": std_word_length(name),
        "abbreviation_ratio": abbreviation_ratio(name),
        "char_coverage_by_valid_words": char_coverage_by_valid_words(name),
        "n_words_segmented": n_words_segmented(name),
        "contains_unicode": int(contains_unicode(name)),
    }
