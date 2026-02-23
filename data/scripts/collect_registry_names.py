"""Collect real package names from PyPI and npm registries.

Sources:
1. PyPI — Simple API (https://pypi.org/simple/)
2. npm — all-the-package-names dataset from GitHub

Usage:
    python -m data.scripts.collect_registry_names --output data/raw/
"""

import argparse
import json
import re
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"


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


def fetch_pypi_names(output_dir: Path) -> int:
    """Fetch all package names from PyPI Simple API."""
    print("Fetching PyPI package names...")
    url = "https://pypi.org/simple/"
    headers = {"Accept": "application/vnd.pypi.simple.v1+json"}

    try:
        # Try JSON API first
        resp = requests.get(url, headers=headers, timeout=120)
        if resp.status_code == 200 and "json" in resp.headers.get("content-type", ""):
            data = resp.json()
            names = [p["name"] for p in data.get("projects", [])]
        else:
            # Fall back to HTML parsing
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            parser = _PyPISimpleParser()
            parser.feed(resp.text)
            names = parser.names
    except requests.RequestException as e:
        print(f"  Failed to fetch PyPI index: {e}")
        return 0

    if names:
        out_file = output_dir / "real_pypi.txt"
        out_file.write_text("\n".join(sorted(set(names))), encoding="utf-8")
        print(f"  Saved {len(names)} PyPI names to {out_file}")

    return len(names)


def fetch_npm_names(output_dir: Path) -> int:
    """Fetch npm package names from the all-the-package-names dataset.

    Source: https://github.com/nice-registry/all-the-package-names
    """
    print("Fetching npm package names...")

    # Try the npm package data directly
    urls = [
        "https://raw.githubusercontent.com/nice-registry/all-the-package-names/master/names.json",
        "https://raw.githubusercontent.com/nice-registry/all-the-package-names/main/names.json",
    ]

    for url in urls:
        try:
            resp = requests.get(url, timeout=120)
            if resp.status_code == 200:
                names = resp.json()
                if isinstance(names, list) and len(names) > 0:
                    out_file = output_dir / "real_npm.txt"
                    out_file.write_text("\n".join(sorted(set(names))), encoding="utf-8")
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
            )
            names_file = Path(tmpdir) / "names.json"
            if names_file.exists():
                names = json.loads(names_file.read_text(encoding="utf-8"))
                if isinstance(names, list):
                    out_file = output_dir / "real_npm.txt"
                    out_file.write_text("\n".join(sorted(set(names))), encoding="utf-8")
                    print(f"  Saved {len(names)} npm names to {out_file}")
                    return len(names)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"  Git clone failed: {e}")

    print("  Could not fetch npm names.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Collect real package names from registries")
    parser.add_argument("--output", type=Path, default=RAW_DIR, help="Output directory")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    total = 0
    total += fetch_pypi_names(args.output)
    total += fetch_npm_names(args.output)

    print(f"\nTotal real package names collected: {total}")


if __name__ == "__main__":
    main()
