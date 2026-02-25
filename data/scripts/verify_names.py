"""Verify extracted names against registries to confirm hallucination status.

Three-tier verification:
  Tier 1: Local registry lookup (instant, from real_pypi.txt / real_npm.txt)
  Tier 2: API verification (PyPI/npm 404 = hallucinated)
  Tier 3: Standard library / builtin check (discard, not a package)

Usage:
    python -m data.scripts.verify_names
    python -m data.scripts.verify_names --force
"""

import argparse
import json
import keyword
import os
import re
import signal
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import requests
from urllib.parse import quote as _url_quote

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"
CHECKPOINT_FILE = RAW_DIR / ".verification_checkpoint.json"
OUTPUT_PYTHON = RAW_DIR / "hallucinated_ollama_python.txt"
OUTPUT_NPM = RAW_DIR / "hallucinated_ollama_npm.txt"
RESULTS_FILE = RAW_DIR / "verification_results.jsonl"
INPUT_FILE = RAW_DIR / "ollama_raw_extractions.jsonl"

USER_AGENT = "PhantomPacket/0.3.0 (research; +https://github.com/ajokunu/phantompacket)"

# Retry config
MAX_RETRIES = 5
BACKOFF_BASE = 5  # seconds, doubles each retry

# Valid package name pattern (letters, digits, hyphens, underscores, dots, and @ for npm scopes)
_VALID_NAME_RE = re.compile(r"^[@a-zA-Z0-9][\w./-]*$")

# Python stdlib
_PY_STDLIB: set[str] = set()
try:
    _PY_STDLIB = sys.stdlib_module_names  # type: ignore[attr-defined]
except AttributeError:
    pass

_NODE_BUILTINS = {
    "assert", "buffer", "child_process", "cluster", "console", "constants",
    "crypto", "dgram", "dns", "domain", "events", "fs", "http", "http2",
    "https", "module", "net", "os", "path", "perf_hooks", "process",
    "punycode", "querystring", "readline", "repl", "stream", "string_decoder",
    "sys", "timers", "tls", "tty", "url", "util", "v8", "vm", "wasi",
    "worker_threads", "zlib",
}

_PY_KEYWORDS = set(keyword.kwlist)

# PEP 503 normalization
_PEP503_RE = re.compile(r"[-_.]+")


class _RateLimiter:
    """Sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float):
        self._max = max_requests
        self._window = window_seconds
        self._timestamps: deque[float] = deque()

    def wait(self):
        """Block until a request slot is available."""
        now = time.time()
        # Evict timestamps outside the window
        while self._timestamps and self._timestamps[0] <= now - self._window:
            self._timestamps.popleft()
        if len(self._timestamps) >= self._max:
            sleep_until = self._timestamps[0] + self._window
            sleep_time = sleep_until - now
            if sleep_time > 0:
                time.sleep(sleep_time)
        self._timestamps.append(time.time())


_pypi_limiter = _RateLimiter(5, 1.0)
_npm_minute_limiter = _RateLimiter(15, 60.0)
_npm_hourly_limiter = _RateLimiter(900, 3600.0)


def _normalize_pypi(name: str) -> str:
    """Normalize a PyPI package name per PEP 503 (lowercase first, then collapse separators)."""
    return _PEP503_RE.sub("-", name.lower())


def _normalize_npm(name: str) -> str:
    """Normalize an npm package name."""
    return name.lower()


def _clean_name(name: str) -> str | None:
    """Clean and validate a package name. Returns None if invalid."""
    name = name.strip()

    # Strip version specifiers
    name = re.sub(r"\s*[><=!~]+\s*[\d].*$", "", name)

    # Strip extras
    name = re.sub(r"\[.*?\]", "", name)

    name = name.strip()

    # Reject invalid names
    if len(name) < 2:
        return None
    if " " in name or "\n" in name or "\t" in name or "\r" in name:
        return None
    if any(ord(c) < 32 for c in name):
        return None
    if name.startswith("-") or name.startswith("."):
        return None
    if "://" in name:
        return None
    if ".." in name:
        return None
    if name in _PY_KEYWORDS:
        return None
    if not _VALID_NAME_RE.match(name):
        return None

    return name


def _load_registry_set(filename: str, normalizer) -> set[str]:
    """Load a registry names file into a normalized set."""
    path = RAW_DIR / filename
    if path.exists() and path.stat().st_size > 500_000_000:  # 500MB
        print(f"  WARNING: {filename} is very large ({path.stat().st_size // 1_000_000}MB). Consider using a bloom filter.")
    if not path.exists():
        print(f"  WARNING: {path} not found — Tier 1 lookup will miss these")
        return set()
    names = path.read_text(encoding="utf-8").strip().splitlines()
    return {normalizer(n.strip()) for n in names if n.strip()}


def _load_checkpoint() -> dict:
    """Load the verification checkpoint.

    Format: ``{"verified": {"{name}||{language}": "real"|"hallucinated"|...}, "offset": int}``
    """
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"verified": {}, "offset": 0}


def _save_checkpoint(checkpoint: dict) -> None:
    """Atomically save the verification checkpoint (write-to-temp then replace)."""
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CHECKPOINT_FILE.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(checkpoint, f)
        os.replace(tmp, CHECKPOINT_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _api_check_pypi(name: str) -> bool | None:
    """Check if a package exists on PyPI. True=real, False=hallucinated, None=transient error."""
    try:
        resp = requests.get(
            f"https://pypi.org/pypi/{_url_quote(name, safe='')}/json",
            timeout=10,
            headers={"User-Agent": USER_AGENT},
        )
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False  # Conclusive: package does not exist
        return None  # Unexpected status, treat as transient
    except requests.Timeout:
        print(f"    PyPI timeout for '{name}'")
        return None
    except requests.ConnectionError:
        print(f"    PyPI connection error for '{name}'")
        return None


def _api_check_npm(name: str) -> bool | None:
    """Check if a package exists on npm. True=real, False=hallucinated, None=transient error."""
    try:
        resp = requests.get(
            f"https://registry.npmjs.org/{_url_quote(name, safe='@/')}",
            timeout=10,
            headers={"User-Agent": USER_AGENT},
        )
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False  # Conclusive: package does not exist
        return None  # Unexpected status, treat as transient
    except requests.Timeout:
        print(f"    npm timeout for '{name}'")
        return None
    except requests.ConnectionError:
        print(f"    npm connection error for '{name}'")
        return None


def _api_check_with_backoff(name: str, checker) -> bool | None:
    """Run an API check with exponential backoff on transient errors only."""
    for attempt in range(MAX_RETRIES):
        result = checker(name)
        if result is not None:
            return result
        delay = BACKOFF_BASE * (2 ** attempt)
        print(f"    Transient error on '{name}', retrying in {delay}s (attempt {attempt + 1})...")
        time.sleep(delay)
    return None


def verify_names(force: bool = False) -> dict[str, int]:
    """Verify all extracted names and write hallucinated names to output files."""
    if not INPUT_FILE.exists():
        print(f"ERROR: {INPUT_FILE} not found. Run generate_hallucinations.py first.")
        return {"python": 0, "npm": 0}

    # Load registry sets for Tier 1
    print("Loading registry name sets...")
    pypi_set = _load_registry_set("real_pypi.txt", _normalize_pypi)
    npm_set = _load_registry_set("real_npm.txt", _normalize_npm)
    print(f"  PyPI: {len(pypi_set)} names, npm: {len(npm_set)} names")

    # Load checkpoint
    checkpoint = _load_checkpoint() if not force else {"verified": {}, "offset": 0}

    # Read all extractions and deduplicate (stream line-by-line to limit memory)
    print("Loading extracted names...")
    extractions: dict[str, dict] = {}
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                name = record.get("name", "")
                language = record.get("language", "python")
                key = f"{name}||{language}"
                if key not in extractions:
                    extractions[key] = record
            except json.JSONDecodeError:
                continue

    print(f"  {len(extractions)} unique name/language pairs to verify")

    # Verify
    hallucinated_python: list[str] = []
    hallucinated_npm: list[str] = []
    results: list[dict] = []
    api_calls = {"pypi": 0, "npm": 0}
    save_counter = 0

    for key, record in extractions.items():
        name = record["name"]
        language = record["language"]

        # Skip unknown languages with warning
        if language not in ("python", "javascript"):
            print(f"  WARNING: skipping '{name}' with unknown language '{language}'")
            continue

        # Skip if already verified (checkpoint/resume)
        if key in checkpoint["verified"]:
            label = checkpoint["verified"][key]
            if label == "hallucinated":
                if language == "python":
                    hallucinated_python.append(name)
                elif language == "javascript":
                    hallucinated_npm.append(name)
            continue

        # Clean name
        clean = _clean_name(name)
        if clean is None:
            checkpoint["verified"][key] = "invalid"
            continue

        # Tier 3: stdlib/builtin check (discard — not a real package or hallucination)
        if language == "python" and clean in _PY_STDLIB:
            checkpoint["verified"][key] = "stdlib"
            continue
        if language == "javascript" and clean in _NODE_BUILTINS:
            checkpoint["verified"][key] = "builtin"
            continue

        # Tier 1: Local registry lookup (instant)
        if language == "python":
            normalized = _normalize_pypi(clean)
            if normalized in pypi_set:
                checkpoint["verified"][key] = "real"
                results.append({
                    "name": clean, "language": language, "label": "real", "tier": 1,
                    "confidence": 0.95,
                })
                continue
        elif language == "javascript":
            normalized = _normalize_npm(clean)
            if normalized in npm_set:
                checkpoint["verified"][key] = "real"
                results.append({
                    "name": clean, "language": language, "label": "real", "tier": 1,
                    "confidence": 0.95,
                })
                continue

        # Tier 2: API verification (for names not found in local registry)
        if language == "python":
            _pypi_limiter.wait()
            api_result = _api_check_with_backoff(clean, _api_check_pypi)
            api_calls["pypi"] += 1
        elif language == "javascript":
            _npm_minute_limiter.wait()
            _npm_hourly_limiter.wait()
            api_result = _api_check_with_backoff(clean, _api_check_npm)
            api_calls["npm"] += 1
        else:
            api_result = None

        if api_result is True:
            checkpoint["verified"][key] = "real"
            results.append({
                "name": clean, "language": language, "label": "real", "tier": 2,
                "confidence": 0.99,
            })
        elif api_result is False:
            checkpoint["verified"][key] = "hallucinated"
            results.append({
                "name": clean, "language": language, "label": "hallucinated", "tier": 2,
                "confidence": 0.90,
            })
            if language == "python":
                hallucinated_python.append(clean)
            elif language == "javascript":
                hallucinated_npm.append(clean)
        else:
            checkpoint["verified"][key] = "unknown"
            results.append({
                "name": clean, "language": language, "label": "unknown", "tier": 2,
                "confidence": 0.50,
            })

        # Save checkpoint periodically
        save_counter += 1
        if save_counter % 100 == 0:
            _save_checkpoint(checkpoint)
            print(f"  Verified {save_counter} names (API calls: {api_calls})")

    # Final save
    _save_checkpoint(checkpoint)

    # Write output files
    if hallucinated_python:
        hallucinated_python = sorted(set(hallucinated_python))
        OUTPUT_PYTHON.write_text("\n".join(hallucinated_python), encoding="utf-8")
        print(f"  Saved {len(hallucinated_python)} hallucinated Python names to {OUTPUT_PYTHON}")

    if hallucinated_npm:
        hallucinated_npm = sorted(set(hallucinated_npm))
        OUTPUT_NPM.write_text("\n".join(hallucinated_npm), encoding="utf-8")
        print(f"  Saved {len(hallucinated_npm)} hallucinated npm names to {OUTPUT_NPM}")

    # Write full results
    if results:
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Saved {len(results)} verification results to {RESULTS_FILE}")

    print(f"\nAPI calls made: PyPI={api_calls['pypi']}, npm={api_calls['npm']}")
    return {"python": len(hallucinated_python), "npm": len(hallucinated_npm)}


def main():
    parser = argparse.ArgumentParser(
        description="Verify extracted names against registries"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-verify all names (ignore checkpoint)"
    )
    args = parser.parse_args()

    # Setup SIGINT handler
    def _sigint_handler(signum, frame):
        print("\n\nInterrupted! Saving checkpoint...")
        sys.exit(1)

    signal.signal(signal.SIGINT, _sigint_handler)

    counts = verify_names(force=args.force)
    print(f"\nVerified hallucinated names: Python={counts['python']}, npm={counts['npm']}")


if __name__ == "__main__":
    main()
