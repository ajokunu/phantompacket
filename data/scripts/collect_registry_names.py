"""Collect real package names from PyPI and npm registries.

Sources:
1. PyPI — Simple API (https://pypi.org/simple/)
2. npm — all-the-package-names dataset from GitHub

Usage:
    python -m data.scripts.collect_registry_names --output data/raw/
    python -m data.scripts.collect_registry_names --pypi-only
    python -m data.scripts.collect_registry_names --npm-only --force
"""

import argparse
import json
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"

MAX_RETRIES = 3
BACKOFF_DELAYS = [5, 15, 45]
FRESHNESS_DAYS = 7


class _PyPISimpleParser(HTMLParser):
    """Parse PyPI simple index HTML to extract package names."""

    def __init__(self):
        super().__init__()
        self.names: list[str] = []
        self._in_a = False

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._in_a = True

    def handle_endtag(self, tag):
        if tag == "a":
            self._in_a = False

    def handle_data(self, data):
        if self._in_a:
            name = data.strip()
            if name:
                self.names.append(name)


def _is_fresh(path: Path, max_age_days: int = FRESHNESS_DAYS) -> bool:
    """Check if a file exists and was modified within max_age_days."""
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return datetime.now() - mtime < timedelta(days=max_age_days)


def _retry_request(url: str, **kwargs) -> requests.Response:
    """Make an HTTP request with retry logic and exponential backoff."""
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            last_exc = e
            if attempt < MAX_RETRIES - 1:
                delay = BACKOFF_DELAYS[attempt]
                print(f"  Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                time.sleep(delay)
    raise last_exc


def fetch_pypi_names(output_dir: Path, force: bool = False) -> int:
    """Fetch all package names from PyPI Simple API."""
    out_file = output_dir / "real_pypi.txt"

    if not force and _is_fresh(out_file):
        count = len(out_file.read_text(encoding="utf-8").strip().splitlines())
        print(f"Skipping PyPI (fresh data exists: {count} names, <{FRESHNESS_DAYS}d old)")
        return count

    print("Fetching PyPI package names...")
    url = "https://pypi.org/simple/"
    headers = {"Accept": "application/vnd.pypi.simple.v1+json"}

    try:
        # Try JSON API first
        resp = _retry_request(url, headers=headers, timeout=120)
        if "json" in resp.headers.get("content-type", ""):
            data = resp.json()
            names = [p["name"] for p in data.get("projects", [])]
        else:
            # Fall back to HTML parsing
            resp = _retry_request(url, timeout=120)
            parser = _PyPISimpleParser()
            parser.feed(resp.text)
            names = parser.names
    except requests.RequestException as e:
        print(f"  Failed to fetch PyPI index after {MAX_RETRIES} attempts: {e}")
        return 0

    if names:
        names = sorted(set(names))
        out_file.write_text("\n".join(names), encoding="utf-8")
        print(f"  Saved {len(names)} PyPI names to {out_file}")

    return len(names)


def fetch_npm_names(output_dir: Path, force: bool = False) -> int:
    """Fetch npm package names from the all-the-package-names dataset.

    Source: https://github.com/nice-registry/all-the-package-names
    """
    out_file = output_dir / "real_npm.txt"

    if not force and _is_fresh(out_file):
        count = len(out_file.read_text(encoding="utf-8").strip().splitlines())
        print(f"Skipping npm (fresh data exists: {count} names, <{FRESHNESS_DAYS}d old)")
        return count

    print("Fetching npm package names...")

    urls = [
        "https://raw.githubusercontent.com/nice-registry/all-the-package-names/master/names.json",
        "https://raw.githubusercontent.com/nice-registry/all-the-package-names/main/names.json",
    ]

    for url in urls:
        try:
            resp = _retry_request(url, timeout=300)
            names = resp.json()
            if isinstance(names, list) and len(names) > 0:
                names = sorted(set(names))
                out_file.write_text("\n".join(names), encoding="utf-8")
                print(f"  Saved {len(names)} npm names to {out_file}")
                return len(names)
        except (requests.RequestException, json.JSONDecodeError) as e:
            print(f"  Failed to fetch from {url}: {e}")

    # Fallback: clone the repo
    print("  Trying git clone fallback...")
    repo_url = "https://github.com/nice-registry/all-the-package-names.git"
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, tmpdir],
                check=True,
                capture_output=True,
                timeout=300,
            )
            names_file = Path(tmpdir) / "names.json"
            if names_file.exists():
                names = json.loads(names_file.read_text(encoding="utf-8"))
                if isinstance(names, list):
                    names = sorted(set(names))
                    out_file.write_text("\n".join(names), encoding="utf-8")
                    print(f"  Saved {len(names)} npm names to {out_file}")
                    return len(names)
        except subprocess.TimeoutExpired:
            print("  Git clone timed out after 300s")
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"  Git clone failed: {e}")

    print("  Could not fetch npm names.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Collect real package names from registries")
    parser.add_argument("--output", type=Path, default=RAW_DIR, help="Output directory")
    parser.add_argument("--force", action="store_true", help="Re-download even if fresh data exists")
    parser.add_argument("--pypi-only", action="store_true", help="Only fetch PyPI names")
    parser.add_argument("--npm-only", action="store_true", help="Only fetch npm names")
    args = parser.parse_args()

    if args.pypi_only and args.npm_only:
        parser.error("Cannot use both --pypi-only and --npm-only")

    args.output.mkdir(parents=True, exist_ok=True)

    total = 0
    if not args.npm_only:
        total += fetch_pypi_names(args.output, force=args.force)
    if not args.pypi_only:
        total += fetch_npm_names(args.output, force=args.force)

    print(f"\nTotal real package names collected: {total}")


if __name__ == "__main__":
    main()
