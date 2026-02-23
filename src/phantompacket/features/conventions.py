"""Group B: Naming convention features (~12 features).

Checks whether a package name conforms to PyPI/npm naming conventions.
"""

import re

from phantompacket.utils.config import (
    NPM_COMMON_PREFIXES,
    NPM_COMMON_SUFFIXES,
    PYPI_COMMON_PREFIXES,
    PYPI_COMMON_SUFFIXES,
)

# PEP 503 normalized name pattern
_PEP503_RE = re.compile(r"^([a-z0-9]([a-z0-9._-]*[a-z0-9])?)$")

# PyPI valid name: letters, digits, hyphens, underscores, periods
_PYPI_NAME_RE = re.compile(r"^([A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?)$")

# npm valid name: lowercase, can start with @scope/
_NPM_NAME_RE = re.compile(r"^(@[a-z0-9-~][a-z0-9-._~]*/)?[a-z0-9][a-z0-9._-]*$")

# npm scoped package
_NPM_SCOPED_RE = re.compile(r"^@[a-z0-9-~][a-z0-9-._~]*/")

# Version suffix pattern
_VERSION_SUFFIX_RE = re.compile(r"[_-]v?\d+(\.\d+)*$")


def _normalize_pep503(name: str) -> str:
    """Normalize per PEP 503: lowercase, collapse [-_.] to -."""
    return re.sub(r"[-_.]+", "-", name.lower())


def _get_segments(name: str) -> list[str]:
    """Split name into segments on hyphens, underscores, and dots."""
    # Strip npm scope if present
    clean = re.sub(r"^@[^/]+/", "", name)
    return [s for s in re.split(r"[-_.]", clean) if s]


def is_valid_pypi_name(name: str) -> bool:
    return bool(_PYPI_NAME_RE.match(name))


def is_valid_npm_name(name: str) -> bool:
    return bool(_NPM_NAME_RE.match(name))


def is_pep503_normalized(name: str) -> bool:
    normalized = _normalize_pep503(name)
    return name == normalized


def has_pypi_prefix(name: str) -> bool:
    segments = _get_segments(name.lower())
    return len(segments) > 0 and segments[0] in PYPI_COMMON_PREFIXES


def has_pypi_suffix(name: str) -> bool:
    segments = _get_segments(name.lower())
    return len(segments) > 0 and segments[-1] in PYPI_COMMON_SUFFIXES


def has_npm_prefix(name: str) -> bool:
    segments = _get_segments(name.lower())
    return len(segments) > 0 and segments[0] in NPM_COMMON_PREFIXES


def has_npm_suffix(name: str) -> bool:
    segments = _get_segments(name.lower())
    return len(segments) > 0 and segments[-1] in NPM_COMMON_SUFFIXES


def n_segments(name: str) -> int:
    return len(_get_segments(name))


def avg_segment_length(name: str) -> float:
    segments = _get_segments(name)
    if not segments:
        return 0.0
    return sum(len(s) for s in segments) / len(segments)


def max_segment_length(name: str) -> int:
    segments = _get_segments(name)
    if not segments:
        return 0
    return max(len(s) for s in segments)


def has_version_suffix(name: str) -> bool:
    return bool(_VERSION_SUFFIX_RE.search(name))


def is_scoped_npm(name: str) -> bool:
    return bool(_NPM_SCOPED_RE.match(name))


def extract_convention_features(name: str) -> dict[str, float]:
    """Extract all naming convention features from a package name."""
    return {
        "is_valid_pypi_name": int(is_valid_pypi_name(name)),
        "is_valid_npm_name": int(is_valid_npm_name(name)),
        "is_pep503_normalized": int(is_pep503_normalized(name)),
        "has_pypi_prefix": int(has_pypi_prefix(name)),
        "has_pypi_suffix": int(has_pypi_suffix(name)),
        "has_npm_prefix": int(has_npm_prefix(name)),
        "has_npm_suffix": int(has_npm_suffix(name)),
        "n_segments": n_segments(name),
        "avg_segment_length": avg_segment_length(name),
        "max_segment_length": max_segment_length(name),
        "has_version_suffix": int(has_version_suffix(name)),
        "is_scoped_npm": int(is_scoped_npm(name)),
    }
