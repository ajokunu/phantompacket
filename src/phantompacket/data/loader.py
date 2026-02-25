"""Data loading utilities — read from parquet and other formats."""

from pathlib import Path

import pandas as pd

from phantompacket.utils.config import PROCESSED_DIR, RAW_DIR


def load_processed(filename: str = "features.parquet") -> pd.DataFrame:
    """Load featurized data from the processed directory."""
    path = PROCESSED_DIR / filename
    # Prevent path traversal
    if not path.resolve().is_relative_to(PROCESSED_DIR.resolve()):
        raise ValueError(f"Filename escapes processed data directory: {filename}")
    if not path.exists():
        raise FileNotFoundError(f"Processed data not found: {path}")
    return pd.read_parquet(path)


def load_raw_names(filename: str, label: int, ecosystem: str = "unknown") -> pd.DataFrame:
    """Load raw package names from a text/csv/json file.

    Args:
        filename: Name of file in data/raw/.
        label: 0 for real, 1 for hallucinated.
        ecosystem: 'pypi', 'npm', or 'unknown'.

    Returns:
        DataFrame with columns: name, label, ecosystem.
    """
    path = RAW_DIR / filename
    # Prevent path traversal
    if not path.resolve().is_relative_to(RAW_DIR.resolve()):
        raise ValueError(f"Filename escapes raw data directory: {filename}")
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        names = path.read_text(encoding="utf-8").strip().splitlines()
        names = [n.strip() for n in names if n.strip()]
    elif suffix == ".csv":
        df = pd.read_csv(path)
        # Assume first column is the name
        names = df.iloc[:, 0].dropna().astype(str).tolist()
    elif suffix in (".json", ".jsonl"):
        df = pd.read_json(path, lines=(suffix == ".jsonl"))
        # Look for common column names
        for col in ["name", "package", "package_name", "pkg"]:
            if col in df.columns:
                names = df[col].dropna().astype(str).tolist()
                break
        else:
            names = df.iloc[:, 0].dropna().astype(str).tolist()
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
        for col in ["name", "package", "package_name", "pkg"]:
            if col in df.columns:
                names = df[col].dropna().astype(str).tolist()
                break
        else:
            names = df.iloc[:, 0].dropna().astype(str).tolist()
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    return pd.DataFrame({
        "name": names,
        "label": label,
        "ecosystem": ecosystem,
    })


def load_all_raw() -> pd.DataFrame:
    """Discover and load all raw data files, returning a combined DataFrame.

    Expects files to follow naming convention:
        hallucinated_*.txt  → label=1
        real_*.txt          → label=0
    Ecosystem is inferred from filename (pypi/npm).
    """
    frames = []
    for path in sorted(RAW_DIR.glob("*")):
        if path.is_dir():
            continue
        name_lower = path.stem.lower()

        # Determine label
        if "hallucinated" in name_lower or "phantom" in name_lower:
            label = 1
        elif "real" in name_lower or "registry" in name_lower:
            label = 0
        else:
            continue  # Skip unknown files

        # Determine ecosystem
        if "pypi" in name_lower or "python" in name_lower:
            ecosystem = "pypi"
        elif "npm" in name_lower or "node" in name_lower:
            ecosystem = "npm"
        else:
            ecosystem = "unknown"

        try:
            df = load_raw_names(path.name, label=label, ecosystem=ecosystem)
            frames.append(df)
        except Exception:
            continue

    if not frames:
        raise FileNotFoundError(f"No recognized data files in {RAW_DIR}")

    return pd.concat(frames, ignore_index=True)
