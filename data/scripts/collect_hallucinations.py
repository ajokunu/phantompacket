"""Collect hallucinated package names from multiple sources.

Sources:
1. Spracklen et al. — PackageHallucination dataset
2. Trend Micro — slopsquatting dataset
3. (Future) Own LLM generation via Ollama

Usage:
    python -m data.scripts.collect_hallucinations --output data/raw/
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"


def fetch_spracklen_dataset(output_dir: Path) -> int:
    """Clone Spracklen et al. PackageHallucination repo and extract names.

    Source: https://github.com/Spracks/PackageHallucination
    """
    print("Fetching Spracklen et al. dataset...")
    repo_url = "https://github.com/Spracks/PackageHallucination.git"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, tmpdir],
                check=True,
                capture_output=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"  Failed to clone Spracklen repo: {e}")
            return 0

        # Look for hallucinated name files
        names = set()
        tmp_path = Path(tmpdir)
        for ext in ("*.json", "*.jsonl", "*.csv", "*.txt"):
            for f in tmp_path.rglob(ext):
                try:
                    text = f.read_text(encoding="utf-8", errors="ignore")
                    if f.suffix == ".jsonl":
                        for line in text.strip().splitlines():
                            try:
                                obj = json.loads(line)
                                # Try common key names
                                for key in ("name", "package", "hallucinated_package", "pkg"):
                                    if key in obj:
                                        names.add(str(obj[key]).strip())
                            except json.JSONDecodeError:
                                continue
                    elif f.suffix == ".json":
                        data = json.loads(text)
                        if isinstance(data, list):
                            for item in data:
                                if isinstance(item, str):
                                    names.add(item.strip())
                                elif isinstance(item, dict):
                                    for key in ("name", "package", "hallucinated_package"):
                                        if key in item:
                                            names.add(str(item[key]).strip())
                    elif f.suffix == ".csv":
                        for line in text.strip().splitlines()[1:]:
                            parts = line.split(",")
                            if parts:
                                names.add(parts[0].strip().strip('"'))
                    elif f.suffix == ".txt":
                        for line in text.strip().splitlines():
                            name = line.strip()
                            if name and not name.startswith("#"):
                                names.add(name)
                except Exception:
                    continue

    if names:
        out_file = output_dir / "hallucinated_spracklen.txt"
        out_file.write_text("\n".join(sorted(names)), encoding="utf-8")
        print(f"  Saved {len(names)} names to {out_file}")

    return len(names)


def fetch_trendmicro_dataset(output_dir: Path) -> int:
    """Download Trend Micro slopsquatting dataset.

    Source: https://github.com/trendmicro/slopsquatting
    """
    print("Fetching Trend Micro slopsquatting dataset...")
    urls = [
        "https://raw.githubusercontent.com/trendmicro/slopsquatting/main/slopsquatting.jsonl",
        "https://raw.githubusercontent.com/trendmicro/slopsquatting/main/data/slopsquatting.jsonl",
    ]

    for url in urls:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                names = set()
                for line in resp.text.strip().splitlines():
                    try:
                        obj = json.loads(line)
                        for key in ("name", "package", "hallucinated_package", "pkg", "package_name"):
                            if key in obj:
                                names.add(str(obj[key]).strip())
                                break
                    except json.JSONDecodeError:
                        continue

                if names:
                    out_file = output_dir / "hallucinated_trendmicro.txt"
                    out_file.write_text("\n".join(sorted(names)), encoding="utf-8")
                    print(f"  Saved {len(names)} names to {out_file}")
                    return len(names)
        except requests.RequestException as e:
            print(f"  Failed to fetch {url}: {e}")

    print("  Could not fetch Trend Micro dataset from any URL.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Collect hallucinated package names")
    parser.add_argument("--output", type=Path, default=RAW_DIR, help="Output directory")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    total = 0
    total += fetch_spracklen_dataset(args.output)
    total += fetch_trendmicro_dataset(args.output)

    print(f"\nTotal hallucinated names collected: {total}")
    if total == 0:
        print("WARNING: No names collected. You may need to check network access or repo URLs.")


if __name__ == "__main__":
    main()
