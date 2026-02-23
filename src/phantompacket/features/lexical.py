"""Group A: Lexical features (~15 features).

Character-level statistics computed directly from the package name string.
"""

import math
import re
from collections import Counter


def name_length(name: str) -> int:
    return len(name)


def name_length_log(name: str) -> float:
    return math.log1p(len(name))


def char_entropy(name: str) -> float:
    """Shannon entropy of character distribution."""
    if not name:
        return 0.0
    counts = Counter(name)
    length = len(name)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def digit_ratio(name: str) -> float:
    if not name:
        return 0.0
    return sum(c.isdigit() for c in name) / len(name)


def alpha_ratio(name: str) -> float:
    if not name:
        return 0.0
    return sum(c.isalpha() for c in name) / len(name)


def lowercase_ratio(name: str) -> float:
    if not name:
        return 0.0
    return sum(c.islower() for c in name) / len(name)


def uppercase_ratio(name: str) -> float:
    if not name:
        return 0.0
    return sum(c.isupper() for c in name) / len(name)


def vowel_consonant_ratio(name: str) -> float:
    """Ratio of vowels to consonants. Returns 0 if no consonants."""
    vowels = sum(1 for c in name.lower() if c in "aeiou")
    consonants = sum(1 for c in name.lower() if c.isalpha() and c not in "aeiou")
    if consonants == 0:
        return 0.0
    return vowels / consonants


def unique_char_ratio(name: str) -> float:
    if not name:
        return 0.0
    return len(set(name)) / len(name)


def n_hyphens(name: str) -> int:
    return name.count("-")


def n_underscores(name: str) -> int:
    return name.count("_")


def n_special_chars(name: str) -> int:
    """Count characters that are not alphanumeric, hyphen, or underscore."""
    return sum(1 for c in name if not c.isalnum() and c not in "-_")


def has_digits(name: str) -> bool:
    return any(c.isdigit() for c in name)


def max_char_run(name: str) -> int:
    """Length of the longest run of the same character."""
    if not name:
        return 0
    max_run = 1
    current_run = 1
    for i in range(1, len(name)):
        if name[i] == name[i - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run


def extract_lexical_features(name: str) -> dict[str, float]:
    """Extract all lexical features from a package name."""
    return {
        "name_length": name_length(name),
        "name_length_log": name_length_log(name),
        "char_entropy": char_entropy(name),
        "digit_ratio": digit_ratio(name),
        "alpha_ratio": alpha_ratio(name),
        "lowercase_ratio": lowercase_ratio(name),
        "uppercase_ratio": uppercase_ratio(name),
        "vowel_consonant_ratio": vowel_consonant_ratio(name),
        "unique_char_ratio": unique_char_ratio(name),
        "n_hyphens": n_hyphens(name),
        "n_underscores": n_underscores(name),
        "n_special_chars": n_special_chars(name),
        "has_digits": int(has_digits(name)),
        "max_char_run": max_char_run(name),
    }
