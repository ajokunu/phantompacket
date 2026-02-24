"""Collect hallucinated package names and LLM generation prompts.

Sources:
1. Spracklen et al. — PackageHallucination prompts (for our Ollama generation)
2. Trend Micro — slopsquatting dataset (modulenotfound field)

Usage:
    python -m data.scripts.collect_hallucinations --output data/raw/
    python -m data.scripts.collect_hallucinations --force
"""

import argparse
import json
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"

MAX_RETRIES = 3
BACKOFF_DELAYS = [5, 15, 45]
FRESHNESS_DAYS = 7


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


def fetch_spracklen_prompts(output_dir: Path, force: bool = False) -> int:
    """Clone Spracklen et al. repo and extract coding prompts for LLM generation.

    The public repo only contains prompts — not the 205K hallucinated names.
    We download the prompts to feed into our own Ollama generation pipeline.

    Source: https://github.com/Spracks/PackageHallucination
    """
    py_out = output_dir / "spracklen_prompts_python.json"
    js_out = output_dir / "spracklen_prompts_javascript.json"

    if not force and _is_fresh(py_out) and _is_fresh(js_out):
        print("Skipping Spracklen prompts (fresh data exists)")
        return 0

    print("Fetching Spracklen et al. prompts...")
    repo_url = "https://github.com/Spracks/PackageHallucination.git"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, tmpdir],
                check=True,
                capture_output=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            print("  Git clone timed out after 120s")
            return 0
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"  WARNING: Failed to clone Spracklen repo: {e}")
            print("  Continuing without Spracklen prompts (custom prompts are sufficient)")
            return 0

        tmp_path = Path(tmpdir)

        # Extract prompts from the 8 JSON files:
        #   Data/Python/{LLM_AT,LLM_LY,SO_AT,SO_LY}.json
        #   Data/Javascript/{LLM_AT,LLM_LY,SO_AT,SO_LY}.json
        prompt_categories = ["LLM_AT", "LLM_LY", "SO_AT", "SO_LY"]
        lang_dirs = {"python": "Python", "javascript": "Javascript"}

        total_prompts = 0
        for lang, dir_name in lang_dirs.items():
            all_prompts = {}
            for cat in prompt_categories:
                json_path = tmp_path / "Data" / dir_name / f"{cat}.json"
                if json_path.exists():
                    try:
                        data = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
                        all_prompts[cat] = data
                        count = len(data) if isinstance(data, (list, dict)) else 0
                        print(f"  Found {count} prompts in {dir_name}/{cat}.json")
                    except (json.JSONDecodeError, OSError) as e:
                        print(f"  Failed to parse {dir_name}/{cat}.json: {e}")
                else:
                    print(f"  {dir_name}/{cat}.json not found")

            if all_prompts:
                out_path = py_out if lang == "python" else js_out
                out_path.write_text(
                    json.dumps(all_prompts, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                count = sum(
                    len(v) if isinstance(v, (list, dict)) else 0
                    for v in all_prompts.values()
                )
                total_prompts += count
                print(f"  Saved {count} {lang} prompts to {out_path}")

        # Copy false_positive_packages.csv if present (useful for validation)
        for fp_file in tmp_path.rglob("false_positive_packages.csv"):
            dest = output_dir / "spracklen_false_positives.csv"
            dest.write_text(
                fp_file.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8"
            )
            print(f"  Saved false positives list to {dest}")
            break

    return total_prompts


def fetch_trendmicro_dataset(output_dir: Path, force: bool = False) -> int:
    """Download Trend Micro slopsquatting dataset and extract hallucinated names.

    The JSONL uses field ``modulenotfound`` (not ``name`` or ``package``).
    Schema: {"model": "...", "question": "...", "modules": [...], "modulenotfound": [...]}

    Source: https://github.com/trendmicro/slopsquatting
    """
    out_file = output_dir / "hallucinated_trendmicro.txt"
    provenance_file = output_dir / "hallucinated_trendmicro_provenance.jsonl"

    if not force and _is_fresh(out_file):
        count = len(out_file.read_text(encoding="utf-8").strip().splitlines())
        print(f"Skipping Trend Micro (fresh data exists: {count} names)")
        return count

    print("Fetching Trend Micro slopsquatting dataset...")
    urls = [
        "https://raw.githubusercontent.com/trendmicro/slopsquatting/main/slopsquatting.jsonl",
        "https://raw.githubusercontent.com/trendmicro/slopsquatting/main/data/slopsquatting.jsonl",
    ]

    for url in urls:
        try:
            resp = _retry_request(url, timeout=60)
        except requests.RequestException as e:
            print(f"  Failed to fetch {url}: {e}")
            continue

        names = set()
        provenance_records = []
        skipped = 0

        for line in resp.text.strip().splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            # Extract hallucinated names from the modulenotfound array
            hallucinated = obj.get("modulenotfound", [])
            if isinstance(hallucinated, list):
                for name in hallucinated:
                    name = str(name).strip()
                    if name:
                        names.add(name)
                        provenance_records.append({
                            "name": name,
                            "source": "trendmicro",
                            "model": obj.get("model", "unknown"),
                            "question": obj.get("question", "")[:200],
                        })

        if skipped > 0:
            print(f"  Skipped {skipped} corrupt JSONL lines")

        if names:
            out_file.write_text("\n".join(sorted(names)), encoding="utf-8")
            print(f"  Saved {len(names)} hallucinated names to {out_file}")

            provenance_lines = [json.dumps(r, ensure_ascii=False) for r in provenance_records]
            provenance_file.write_text("\n".join(provenance_lines), encoding="utf-8")
            print(f"  Saved {len(provenance_records)} provenance records to {provenance_file}")

            return len(names)

    print("  Could not fetch Trend Micro dataset from any URL.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Collect hallucinated package names")
    parser.add_argument("--output", type=Path, default=RAW_DIR, help="Output directory")
    parser.add_argument("--force", action="store_true", help="Re-download even if fresh data exists")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    prompt_count = fetch_spracklen_prompts(args.output, force=args.force)
    name_count = fetch_trendmicro_dataset(args.output, force=args.force)

    print(f"\nSpracklen prompts downloaded: {prompt_count}")
    print(f"Trend Micro hallucinated names: {name_count}")
    if name_count == 0:
        print("WARNING: No hallucinated names collected. Check network access or repo URLs.")


if __name__ == "__main__":
    main()
