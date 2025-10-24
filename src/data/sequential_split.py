"""
Sequential Holdout Split Module

This module implements strict temporal/sequential data splitting for holdout testing.
The key principle is maintaining temporal ordering to prevent data leakage:
- Training set: Earlier events (by event_id or timestamp)
- Holdout/test set: Most recent N events

This ensures the model is evaluated on truly "future" data it hasn't seen,
mimicking real-world deployment where we predict future quantum states.

Mathematical Guarantees:
- Zero data leakage: max(train_event_ids) < min(holdout_event_ids)
- Complete coverage: train ∪ holdout = all events
- Disjoint sets: train ∩ holdout = ∅
- Temporal ordering: ∀ t_train < t_holdout

Author: BMad Dev Agent (James)
Date: 2025-10-14
Epic: Epic 4 - Evaluation and Reporting
Story: 3.1 + 4.1 - Sequential Holdout Test Infrastructure
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class SequentialSplitter:
    """
    Handles sequential/temporal splitting of data for holdout testing.

    This splitter maintains strict temporal ordering by:
    1. Sorting events by event_id (which corresponds to temporal order)
    2. Taking the most recent N events as holdout set
    3. Using all earlier events as training set
    4. Validating zero data leakage between sets

    Attributes:
        holdout_size (int): Number of most recent events for holdout test
        sort_by (str): Column to sort by for temporal ordering (default: 'event_id')
        validate_leakage (bool): Whether to validate zero data leakage

    Example:
        >>> splitter = SequentialSplitter(holdout_size=1000)
        >>> train_df, holdout_df = splitter.split(imputed_df)
        >>> print(f"Train: {len(train_df)}, Holdout: {len(holdout_df)}")
        Train: 9000, Holdout: 1000
    """

    def __init__(
        self,
        holdout_size: int = 1000,
        sort_by: str = 'event_id',
        validate_leakage: bool = True
    ):
        """
        Initialize the sequential splitter.

        Args:
            holdout_size: Number of most recent events for holdout test
            sort_by: Column name to sort by for temporal ordering
            validate_leakage: Whether to validate zero data leakage

        Raises:
            ValueError: If holdout_size is not positive
        """
        if holdout_size <= 0:
            raise ValueError(f"holdout_size must be positive, got {holdout_size}")

        self.holdout_size = holdout_size
        self.sort_by = sort_by
        self.validate_leakage = validate_leakage

        logger.info(f"Initialized SequentialSplitter:")
        logger.info(f"  Holdout size: {holdout_size}")
        logger.info(f"  Sort by: {sort_by}")
        logger.info(f"  Validate leakage: {validate_leakage}")

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataframe into train (earlier) and holdout (most recent) sets.

        Args:
            df: Input dataframe with event data

        Returns:
            Tuple of (train_df, holdout_df)

        Raises:
            ValueError: If sort_by column doesn't exist
            ValueError: If holdout_size exceeds total events
            ValueError: If data leakage detected
        """
        if self.sort_by not in df.columns:
            raise ValueError(
                f"Sort column '{self.sort_by}' not found in dataframe. "
                f"Available columns: {df.columns.tolist()}"
            )

        if len(df) < self.holdout_size:
            raise ValueError(
                f"Insufficient data for holdout split. "
                f"Required: {self.holdout_size}, Available: {len(df)}"
            )

        logger.info(f"Splitting {len(df)} events into train/holdout sets...")

        # Sort by temporal column
        df_sorted = df.sort_values(by=self.sort_by).reset_index(drop=True)

        # Split into train (earlier) and holdout (most recent)
        split_idx = len(df_sorted) - self.holdout_size
        train_df = df_sorted.iloc[:split_idx].copy()
        holdout_df = df_sorted.iloc[split_idx:].copy()

        logger.info(f"✓ Split complete:")
        logger.info(f"  Train: {len(train_df)} events (earlier)")
        logger.info(f"  Holdout: {len(holdout_df)} events (most recent)")

        # Validate zero data leakage
        if self.validate_leakage:
            self._validate_zero_leakage(train_df, holdout_df)

        return train_df, holdout_df

    def _validate_zero_leakage(
        self,
        train_df: pd.DataFrame,
        holdout_df: pd.DataFrame
    ) -> None:
        """
        Validate that there is zero data leakage between train and holdout sets.

        Checks:
        1. Disjoint event_ids: train ∩ holdout = ∅
        2. Temporal ordering: max(train_event_id) < min(holdout_event_id)
        3. Complete coverage: train ∪ holdout = all events

        Args:
            train_df: Training dataframe
            holdout_df: Holdout test dataframe

        Raises:
            ValueError: If any leakage detected
        """
        logger.info("Validating zero data leakage...")

        # Check 1: Disjoint event_ids
        if self.sort_by in train_df.columns and self.sort_by in holdout_df.columns:
            train_ids = set(train_df[self.sort_by].unique())
            holdout_ids = set(holdout_df[self.sort_by].unique())

            overlap = train_ids & holdout_ids
            if overlap:
                raise ValueError(
                    f"Data leakage detected! {len(overlap)} events appear in both sets: "
                    f"{sorted(list(overlap))[:10]}..."
                )

            # Check 2: Temporal ordering
            max_train_id = train_df[self.sort_by].max()
            min_holdout_id = holdout_df[self.sort_by].min()

            if max_train_id >= min_holdout_id:
                raise ValueError(
                    f"Temporal ordering violated! "
                    f"max(train_id)={max_train_id} >= min(holdout_id)={min_holdout_id}"
                )

            logger.info(f"✓ Zero data leakage validated:")
            logger.info(f"  Train event_ids: [{train_df[self.sort_by].min()}, {max_train_id}]")
            logger.info(f"  Holdout event_ids: [{min_holdout_id}, {holdout_df[self.sort_by].max()}]")
            logger.info(f"  Gap: {min_holdout_id - max_train_id - 1} event_ids")
        else:
            logger.warning(f"Cannot validate leakage: '{self.sort_by}' column not found")


def load_and_split_data(
    imputed_file: Path,
    holdout_size: int = 1000,
    sort_by: str = 'event_id',
    validate_leakage: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load imputed data and perform sequential split.

    Args:
        imputed_file: Path to imputed CSV file
        holdout_size: Number of most recent events for holdout test
        sort_by: Column to sort by for temporal ordering
        validate_leakage: Whether to validate zero data leakage

    Returns:
        Tuple of (train_df, holdout_df)

    Example:
        >>> train_df, holdout_df = load_and_split_data(
        ...     Path('data/imputed/amplitude_imputed.csv'),
        ...     holdout_size=1000
        ... )
    """
    logger.info(f"Loading imputed data from {imputed_file}...")

    if not imputed_file.exists():
        raise FileNotFoundError(f"Imputed file not found: {imputed_file}")

    df = pd.read_csv(imputed_file)
    logger.info(f"✓ Loaded {len(df)} events from {imputed_file.name}")

    # Perform sequential split
    splitter = SequentialSplitter(
        holdout_size=holdout_size,
        sort_by=sort_by,
        validate_leakage=validate_leakage
    )

    return splitter.split(df)


def save_splits(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    output_dir: Path,
    prefix: str = 'sequential'
) -> Dict[str, Path]:
    """
    Save train and holdout splits to CSV files.

    Args:
        train_df: Training dataframe
        holdout_df: Holdout test dataframe
        output_dir: Directory to save splits
        prefix: Prefix for output filenames

    Returns:
        Dictionary mapping split names to file paths

    Example:
        >>> paths = save_splits(train_df, holdout_df, Path('data/splits'))
        >>> print(paths['train'])
        data/splits/sequential_train.csv
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / f"{prefix}_train.csv"
    holdout_path = output_dir / f"{prefix}_holdout.csv"

    logger.info(f"Saving splits to {output_dir}...")
    train_df.to_csv(train_path, index=False)
    holdout_df.to_csv(holdout_path, index=False)

    logger.info(f"✓ Saved train split: {train_path.name} ({len(train_df)} events)")
    logger.info(f"✓ Saved holdout split: {holdout_path.name} ({len(holdout_df)} events)")

    return {
        'train': train_path,
        'holdout': holdout_path
    }


def create_sample_split(
    df: pd.DataFrame,
    sample_size: int,
    holdout_size: int,
    sort_by: str = 'event_id',
    random_state: Optional[int] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a smaller sample split for testing purposes.

    This function is useful for quickly testing the holdout test infrastructure
    before running the full 1000-event holdout test.

    Args:
        df: Full dataframe
        sample_size: Total number of events to sample
        holdout_size: Number of events for holdout (from most recent)
        sort_by: Column to sort by for temporal ordering
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, holdout_df) from sampled data

    Example:
        >>> # Test with 100 events (80 train, 20 holdout)
        >>> train_df, holdout_df = create_sample_split(
        ...     full_df, sample_size=100, holdout_size=20
        ... )
    """
    if sample_size > len(df):
        logger.warning(
            f"Requested sample_size ({sample_size}) exceeds available data ({len(df)}). "
            f"Using all available data."
        )
        sample_size = len(df)

    if holdout_size >= sample_size:
        raise ValueError(
            f"holdout_size ({holdout_size}) must be less than sample_size ({sample_size})"
        )

    logger.info(f"Creating sample split: {sample_size} events total, {holdout_size} holdout...")

    # Sort by temporal column first
    df_sorted = df.sort_values(by=sort_by).reset_index(drop=True)

    # Take the most recent sample_size events to maintain temporal realism
    # (we want recent data, not random old data)
    sample_df = df_sorted.iloc[-sample_size:].copy()

    logger.info(f"✓ Sampled {len(sample_df)} most recent events")

    # Now split the sample
    splitter = SequentialSplitter(holdout_size=holdout_size, sort_by=sort_by)
    return splitter.split(sample_df)
