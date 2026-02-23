"""Stratified train/validation/test splitting with data leakage prevention."""

import pandas as pd
from sklearn.model_selection import train_test_split

from phantompacket.utils.config import RANDOM_SEED, TEST_RATIO, TRAIN_RATIO, VAL_RATIO


def stratified_split(
    df: pd.DataFrame,
    label_col: str = "label",
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train/val/test with stratification on the label.

    Args:
        df: DataFrame with at least a label column.
        label_col: Name of the label column.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
        f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
    )

    # First split: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    train_df, val_test_df = train_test_split(
        df,
        test_size=val_test_ratio,
        stratify=df[label_col],
        random_state=seed,
    )

    # Second split: val vs test
    relative_test_ratio = test_ratio / val_test_ratio
    val_df, test_df = train_test_split(
        val_test_df,
        test_size=relative_test_ratio,
        stratify=val_test_df[label_col],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def holdout_by_source(
    df: pd.DataFrame,
    holdout_source: str,
    source_col: str = "source",
    label_col: str = "label",
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hold out all data from a specific source (e.g., one LLM's hallucinations).

    Returns:
        Tuple of (train_df, val_df, test_df, holdout_df).
    """
    holdout_df = df[df[source_col] == holdout_source].reset_index(drop=True)
    remaining = df[df[source_col] != holdout_source].reset_index(drop=True)

    train_df, val_df, test_df = stratified_split(remaining, label_col=label_col, seed=seed)

    return train_df, val_df, test_df, holdout_df
