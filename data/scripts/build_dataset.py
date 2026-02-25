"""Assemble final dataset from all sources and run quality checks.

Loads all raw data files, deduplicates, resolves cross-source conflicts,
balances classes, and validates the result.

Usage:
    python -m data.scripts.build_dataset
    python -m data.scripts.build_dataset --output data/raw/
"""

import argparse
import json
import random
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

# Add src/ to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from _utils import validate_output_dir
from phantompacket.features.pipeline import preprocess_name
from phantompacket.utils.config import RANDOM_SEED, RAW_DIR, REAL_TO_HALLUCINATED_RATIO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

assert isinstance(RANDOM_SEED, int), f"RANDOM_SEED must be int, got {type(RANDOM_SEED)}"

MANIFEST_FILE = RAW_DIR / "dataset_manifest.json"

# Quality thresholds
MIN_HALLUCINATED = 1_000
MIN_REAL = 2_000


def _load_names(filepath: Path) -> list[str]:
    """Load names from a text file, one per line."""
    if not filepath.exists():
        return []
    return [
        n.strip()
        for n in filepath.read_text(encoding="utf-8").strip().splitlines()
        if n.strip()
    ]


def _has_garbage(name: str) -> bool:
    """Check if a name contains garbage characters (control chars, etc.)."""
    if not name.strip():
        return True
    return any(unicodedata.category(c).startswith("C") for c in name)


def _report_check(name: str, result: dict):
    """Print a quality check result."""
    status = "PASS" if result.get("passed", False) else "FAIL"
    details = {k: v for k, v in result.items() if k != "passed"}
    print(f"  [{status}] {name}: {details}")


def build_dataset(output_dir: Path | None = None) -> dict:
    """Build the final dataset from all raw sources."""
    if output_dir is None:
        output_dir = RAW_DIR

    manifest: dict = {
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "sources": {},
        "quality_checks": {},
        "conflicts": [],
    }

    # === Load all sources ===
    print("Loading data sources...")

    # Real registry files are required
    pypi_path = output_dir / "real_pypi.txt"
    npm_path = output_dir / "real_npm.txt"
    for required in (pypi_path, npm_path):
        if not required.exists():
            print(f"ERROR: Required file not found: {required}")
            print("Run collect_registry_names.py first.")
            sys.exit(1)

    real_pypi = _load_names(pypi_path)
    real_npm = _load_names(npm_path)

    # Hallucinated files are optional (warn + empty list)
    hall_trendmicro_path = output_dir / "hallucinated_trendmicro.txt"
    hall_ollama_py_path = output_dir / "hallucinated_ollama_python.txt"
    hall_ollama_npm_path = output_dir / "hallucinated_ollama_npm.txt"

    hall_trendmicro = _load_names(hall_trendmicro_path)
    hall_ollama_py = _load_names(hall_ollama_py_path)
    hall_ollama_npm = _load_names(hall_ollama_npm_path)

    for path, label in [
        (hall_trendmicro_path, "Trend Micro"),
        (hall_ollama_py_path, "Ollama Python"),
        (hall_ollama_npm_path, "Ollama npm"),
    ]:
        if not path.exists():
            print(f"  WARNING: {label} file not found ({path}), using empty list")

    manifest["sources"] = {
        "real_pypi": len(real_pypi),
        "real_npm": len(real_npm),
        "hallucinated_trendmicro": len(hall_trendmicro),
        "hallucinated_ollama_python": len(hall_ollama_py),
        "hallucinated_ollama_npm": len(hall_ollama_npm),
    }

    print(f"  Real: PyPI={len(real_pypi)}, npm={len(real_npm)}")
    print(
        f"  Hallucinated: TrendMicro={len(hall_trendmicro)}, "
        f"Ollama-Python={len(hall_ollama_py)}, Ollama-npm={len(hall_ollama_npm)}"
    )

    # === Preprocess and validate all names ===
    print("\nPreprocessing names...")

    def _preprocess_set(names: list[str]) -> set[str]:
        cleaned = set()
        for name in names:
            clean = preprocess_name(name)
            if clean and not _has_garbage(clean):
                cleaned.add(clean)
        return cleaned

    real_pypi_set = _preprocess_set(real_pypi)
    real_npm_set = _preprocess_set(real_npm)
    real_all = real_pypi_set | real_npm_set

    hall_trendmicro_set = _preprocess_set(hall_trendmicro)
    hall_ollama_py_set = _preprocess_set(hall_ollama_py)
    hall_ollama_npm_set = _preprocess_set(hall_ollama_npm)
    hall_all = hall_trendmicro_set | hall_ollama_py_set | hall_ollama_npm_set

    # === Cross-source conflict resolution ===
    print("\nResolving cross-source conflicts...")
    conflicts = real_all & hall_all

    if conflicts:
        print(f"  Found {len(conflicts)} names in BOTH real and hallucinated sets")
        # Ground truth: if a name exists on the registry right now, it is real.
        # An LLM may have hallucinated a name that later got registered, or
        # the name may have been a false positive in hallucination extraction.
        # WARNING: An attacker could register hallucinated names (slopsquatting)
        # to remove them from the training set. Monitor conflict rates over time.
        print("  Resolving in favor of 'real' (registry existence = ground truth)")
        print("  NOTE: High conflict counts may indicate active slopsquatting campaigns")
        for name in sorted(conflicts)[:10]:
            print(f"    - {name}")
        if len(conflicts) > 10:
            print(f"    ... and {len(conflicts) - 10} more")

        hall_trendmicro_set -= conflicts
        hall_ollama_py_set -= conflicts
        hall_ollama_npm_set -= conflicts
        hall_all -= conflicts

        sorted_conflicts = sorted(conflicts)
        manifest["conflict_count"] = len(conflicts)
        if len(sorted_conflicts) > 500:
            # Write full list to separate file
            conflicts_file = output_dir / "dataset_conflicts_full.txt"
            conflicts_file.write_text("\n".join(sorted_conflicts), encoding="utf-8")
            manifest["conflicts"] = sorted_conflicts[:500]
            manifest["conflicts_full_file"] = str(conflicts_file.name)
            print(f"  Full conflict list ({len(sorted_conflicts)}) written to {conflicts_file}")
        else:
            manifest["conflicts"] = sorted_conflicts
    else:
        print("  No conflicts found")

    # === Deduplicate within hallucinated sources ===
    hall_dedup: dict[str, str] = {}
    for name in hall_trendmicro_set:
        hall_dedup[name] = "unknown"  # TrendMicro doesn't specify ecosystem
    for name in hall_ollama_py_set:
        hall_dedup[name] = "pypi"
    for name in hall_ollama_npm_set:
        hall_dedup[name] = "npm"

    total_hallucinated = len(hall_dedup)
    total_real = len(real_all)

    manifest["after_dedup"] = {
        "real_total": total_real,
        "hallucinated_total": total_hallucinated,
        "conflicts_resolved": len(conflicts),
    }

    print(f"\nAfter dedup: {total_real} real, {total_hallucinated} hallucinated")

    # === Balance classes ===
    target_real = min(total_real, total_hallucinated * REAL_TO_HALLUCINATED_RATIO)
    print(f"\nBalancing: target ratio {REAL_TO_HALLUCINATED_RATIO}:1 -> {target_real} real names")

    rng = random.Random(RANDOM_SEED)

    # Stratify by ecosystem when sampling real names
    real_pypi_list = sorted(real_pypi_set)
    real_npm_list = sorted(real_npm_set)

    if target_real < total_real:
        pypi_fraction = len(real_pypi_set) / total_real if total_real > 0 else 0.5
        n_pypi = int(target_real * pypi_fraction)
        n_npm = target_real - n_pypi

        # Cap to available counts and redistribute remainder
        if n_pypi > len(real_pypi_list):
            n_pypi = len(real_pypi_list)
            n_npm = min(target_real - n_pypi, len(real_npm_list))
        if n_npm > len(real_npm_list):
            n_npm = len(real_npm_list)
            n_pypi = min(target_real - n_npm, len(real_pypi_list))

        if n_pypi < len(real_pypi_list):
            real_pypi_list = sorted(rng.sample(real_pypi_list, n_pypi))
        if n_npm < len(real_npm_list):
            real_npm_list = sorted(rng.sample(real_npm_list, n_npm))

    manifest["sampling"] = {
        "target_real": target_real,
        "sampled_pypi": len(real_pypi_list),
        "sampled_npm": len(real_npm_list),
        "ratio": REAL_TO_HALLUCINATED_RATIO,
    }

    # === Quality Checks ===
    print("\nRunning quality checks...")
    checks: dict[str, dict] = {}

    # Check 1: Minimum size
    checks["min_hallucinated"] = {
        "threshold": MIN_HALLUCINATED,
        "actual": total_hallucinated,
        "passed": total_hallucinated >= MIN_HALLUCINATED,
    }
    _report_check("Minimum hallucinated names", checks["min_hallucinated"])

    actual_real = len(real_pypi_list) + len(real_npm_list)
    checks["min_real"] = {
        "threshold": MIN_REAL,
        "actual": actual_real,
        "passed": actual_real >= MIN_REAL,
    }
    _report_check("Minimum real names", checks["min_real"])

    # Check 2: No overlap
    final_real = set(real_pypi_list) | set(real_npm_list)
    final_hall = set(hall_dedup.keys())
    overlap = final_real & final_hall
    checks["no_overlap"] = {
        "overlap_count": len(overlap),
        "passed": len(overlap) == 0,
    }
    _report_check("No real/hallucinated overlap", checks["no_overlap"])

    # Check 3: Name validity
    invalid_count = 0
    for name in list(final_real) + list(final_hall):
        if preprocess_name(name) is None:
            invalid_count += 1
    checks["name_validity"] = {
        "invalid_count": invalid_count,
        "passed": invalid_count == 0,
    }
    _report_check("All names pass preprocess_name()", checks["name_validity"])

    # Check 4: No garbage
    garbage_count = sum(
        1 for name in list(final_real) + list(final_hall) if _has_garbage(name)
    )
    checks["no_garbage"] = {
        "garbage_count": garbage_count,
        "passed": garbage_count == 0,
    }
    _report_check("No garbage characters", checks["no_garbage"])

    # Check 5: Distribution stats
    all_names = list(final_real) + list(final_hall)
    lengths = [len(n) for n in all_names]
    checks["distribution"] = {
        "total_names": len(all_names),
        "mean_length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "real_count": len(final_real),
        "hallucinated_count": len(final_hall),
        "passed": True,
    }
    _report_check("Distribution stats", checks["distribution"])

    manifest["quality_checks"] = checks

    # === Check for failures ===
    # Critical checks gate the build; advisory checks only warn
    critical_checks = {"min_hallucinated", "min_real", "no_overlap"}
    critical_failed = [k for k in critical_checks if not checks.get(k, {}).get("passed", True)]
    advisory_failed = [
        k for k, v in checks.items()
        if k not in critical_checks and not v.get("passed", True)
    ]

    if advisory_failed:
        print(f"\nWARNING: advisory check(s) failed: {', '.join(advisory_failed)}")

    if critical_failed:
        print(f"\nFATAL: {len(critical_failed)} critical check(s) FAILED: {', '.join(critical_failed)}")
        print("Cannot build dataset with these failures.")
        # Still write manifest for debugging
        MANIFEST_FILE.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        sys.exit(1)
    else:
        print("\nAll critical quality checks PASSED")

    # === Write manifest ===
    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nManifest: {MANIFEST_FILE}")

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build final dataset from all sources")
    parser.add_argument("--output", type=Path, default=RAW_DIR, help="Output directory")
    args = parser.parse_args()

    validate_output_dir(args.output, PROJECT_ROOT)
    build_dataset(args.output)


if __name__ == "__main__":
    main()
