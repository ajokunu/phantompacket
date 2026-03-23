"""End-to-end pipeline: load raw data, balance, split, extract features, train models.

Usage:
    python data/scripts/run_pipeline.py
    python data/scripts/run_pipeline.py --skip-training
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Add src/ and data/scripts/ to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "data" / "scripts"))

import numpy as np
import pandas as pd

from phantompacket.data.loader import load_all_raw
from phantompacket.data.splitter import stratified_split
from phantompacket.features.pipeline import extract_features_batch, preprocess_name
from phantompacket.features.statistical import StatisticalFeaturizer
from phantompacket.utils.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    REAL_TO_HALLUCINATED_RATIO,
)


def balance_dataset(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Downsample real names to maintain target ratio with hallucinated names."""
    hall_df = df[df["label"] == 1]
    real_df = df[df["label"] == 0]

    target_real = min(len(real_df), len(hall_df) * REAL_TO_HALLUCINATED_RATIO)
    print(f"  Hallucinated: {len(hall_df)}, Real: {len(real_df)} -> sampling {target_real} real")

    if target_real < len(real_df):
        real_df = real_df.sample(n=target_real, random_state=seed)

    return pd.concat([real_df, hall_df], ignore_index=True)


def run_pipeline(skip_training: bool = False):
    """Run the full pipeline from raw data to trained models."""
    start = time.time()

    # Step 1: Load and balance raw data
    print("=" * 60)
    print("STEP 1: Loading and balancing raw data")
    print("=" * 60)
    raw_df = load_all_raw()
    print(f"  Loaded {len(raw_df)} total raw names")
    print(f"  Label distribution: {raw_df['label'].value_counts().to_dict()}")

    # Deduplicate by name (keep first occurrence)
    raw_df = raw_df.drop_duplicates(subset=["name"], keep="first")
    print(f"  After dedup: {len(raw_df)} names")

    balanced_df = balance_dataset(raw_df)
    print(f"  Balanced dataset: {len(balanced_df)} names")

    # Step 2: Stratified split
    print(f"\n{'=' * 60}")
    print("STEP 2: Stratified train/val/test split (70/15/15)")
    print("=" * 60)
    train_df, val_df, test_df = stratified_split(balanced_df)
    print(f"  Train: {len(train_df)} (hall={sum(train_df['label']==1)}, real={sum(train_df['label']==0)})")
    print(f"  Val:   {len(val_df)} (hall={sum(val_df['label']==1)}, real={sum(val_df['label']==0)})")
    print(f"  Test:  {len(test_df)} (hall={sum(test_df['label']==1)}, real={sum(test_df['label']==0)})")

    # Step 3: Fit StatisticalFeaturizer on training real names ONLY
    print(f"\n{'=' * 60}")
    print("STEP 3: Fitting StatisticalFeaturizer on training real names")
    print("=" * 60)
    train_real_names = train_df[train_df["label"] == 0]["name"].tolist()
    print(f"  Fitting on {len(train_real_names)} real training names...")
    stat_featurizer = StatisticalFeaturizer()
    t0 = time.time()
    stat_featurizer.fit(train_real_names)
    print(f"  Fitted in {time.time() - t0:.1f}s")

    # Save featurizer for later use
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    featurizer_path = PROCESSED_DIR / "statistical_featurizer.pkl"
    stat_featurizer.save(featurizer_path)
    print(f"  Saved featurizer to {featurizer_path}")

    # Step 4: Extract features for each split
    print(f"\n{'=' * 60}")
    print("STEP 4: Extracting features (5 groups, ~65 features)")
    print("=" * 60)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n  Extracting {split_name} features ({len(split_df)} names)...")
        t0 = time.time()
        features_df = extract_features_batch(
            names=split_df["name"].tolist(),
            labels=split_df["label"].tolist(),
            ecosystems=split_df["ecosystem"].tolist() if "ecosystem" in split_df.columns else None,
            statistical_featurizer=stat_featurizer,
        )
        elapsed = time.time() - t0
        print(f"    {len(features_df)} valid rows, {len(features_df.columns)} columns in {elapsed:.1f}s")

        # Save to parquet
        out_path = PROCESSED_DIR / f"{split_name}.parquet"
        features_df.to_parquet(out_path, index=False)
        print(f"    Saved to {out_path}")

    # Step 5: Train models (optional)
    if not skip_training:
        print(f"\n{'=' * 60}")
        print("STEP 5: Training 12 models with hyperparameter tuning")
        print("=" * 60)
        from phantompacket.models.train import train_all

        train_features = pd.read_parquet(PROCESSED_DIR / "train.parquet")
        print(f"  Training on {len(train_features)} samples, {len([c for c in train_features.columns if c not in {'name', 'label', 'ecosystem', 'source'}])} features")

        results = train_all(
            train_features,
            save_dir=MODELS_DIR,
        )

        # Print summary
        print(f"\n{'=' * 60}")
        print("MODEL TRAINING RESULTS")
        print("=" * 60)
        for r in sorted(results, key=lambda x: x["best_score"] or 0, reverse=True):
            score = f"{r['best_score']:.4f}" if r["best_score"] is not None else "N/A"
            print(f"  {r['name']:<25} F1={score}")

        # Save results summary
        summary = []
        for r in results:
            summary.append({
                "name": r["name"],
                "best_score": r["best_score"],
                "best_params": {k: str(v) for k, v in r["best_params"].items()},
            })
        summary_path = PROCESSED_DIR / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n  Summary saved to {summary_path}")
    else:
        print("\n  Skipping training (--skip-training)")

    total = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete in {total:.1f}s")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Run full PhantomPacket ML pipeline")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    args = parser.parse_args()
    run_pipeline(skip_training=args.skip_training)


if __name__ == "__main__":
    main()
