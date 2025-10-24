"""
Holdout Test Runner Module

This module implements comprehensive holdout testing with detailed metrics collection.

Key Features:
1. Run predictions on holdout test set using trained ranker models
2. Collect detailed metrics at each prediction step:
   - Per-event wrong predictions count
   - Top-k accuracy, precision, recall metrics
   - Prediction timing (per event and cumulative)
   - Model-specific information (feature importance, attention weights, etc.)
3. Save all metrics for post-processing and analysis
4. Support both sample tests (smaller) and full holdout tests (1000 events)

The detailed metrics collection enables understanding of:
- Which prediction steps affect accuracy
- How computational steps can be tweaked to improve performance
- Where models excel vs. struggle (event-level analysis)
- Opportunities to maximize extreme outcomes (0/5 or 5/5 wrong)

Author: BMad Dev Agent (James)
Date: 2025-10-14
Epic: Epic 4 - Evaluation and Reporting
Story: 4.3 - Detailed Metrics Collection
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from ..modeling.rankers import BaseRanker
from .metrics import (
    WrongPredictionsMetric,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_top_k_accuracy,
)

logger = logging.getLogger(__name__)


class HoldoutTestRunner:
    """
    Runs holdout tests on trained ranker models with comprehensive metrics collection.

    This runner executes predictions on holdout test data and collects detailed metrics
    at each step to enable thorough analysis and optimization.

    Attributes:
        ranker (BaseRanker): Trained ranker model to evaluate
        k (int): Number of top predictions to consider (default: 20)
        position_columns (List[str]): Column names for actual positions
        metrics_collector (WrongPredictionsMetric): Metrics computation engine
        collect_timing (bool): Whether to collect timing metrics
        collect_model_internals (bool): Whether to collect model-specific internals

    Example:
        >>> runner = HoldoutTestRunner(ranker, k=20)
        >>> results = runner.run_holdout_test(holdout_df)
        >>> print(results['summary'])
    """

    def __init__(
        self,
        ranker: BaseRanker,
        k: int = 20,
        position_columns: Optional[List[str]] = None,
        collect_timing: bool = True,
        collect_model_internals: bool = True,
    ):
        """
        Initialize the holdout test runner.

        Args:
            ranker: Trained ranker model to evaluate
            k: Number of top predictions to consider
            position_columns: Column names for actual positions
            collect_timing: Whether to collect timing metrics
            collect_model_internals: Whether to collect model internals
        """
        self.ranker = ranker
        self.k = k
        self.collect_timing = collect_timing
        self.collect_model_internals = collect_model_internals

        if position_columns is None:
            self.position_columns = ['q_1', 'q_2', 'q_3', 'q_4', 'q_5']
        else:
            self.position_columns = position_columns

        self.metrics_collector = WrongPredictionsMetric(
            k=k,
            position_columns=position_columns
        )

        logger.info(f"Initialized HoldoutTestRunner:")
        logger.info(f"  Ranker: {type(ranker).__name__}")
        logger.info(f"  Top-k: {k}")
        logger.info(f"  Collect timing: {collect_timing}")
        logger.info(f"  Collect model internals: {collect_model_internals}")

    def run_holdout_test(
        self,
        holdout_df: pd.DataFrame,
        test_name: str = "Holdout Test",
        save_detailed_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run holdout test on test data and collect comprehensive metrics.

        Args:
            holdout_df: Holdout test dataframe
            test_name: Name of the test for reporting
            save_detailed_results: Whether to save detailed per-event results

        Returns:
            Dictionary containing:
            - 'summary': Summary statistics and distribution
            - 'per_event_metrics': Detailed metrics for each event
            - 'timing_info': Timing breakdown
            - 'model_internals': Model-specific information (if available)
            - 'test_metadata': Test configuration and metadata
        """
        logger.info(f"=" * 70)
        logger.info(f"Running Holdout Test: {test_name}")
        logger.info(f"=" * 70)
        logger.info(f"Holdout size: {len(holdout_df)} events")

        # Validate required columns
        self._validate_dataframe(holdout_df)

        # Initialize results structure
        results = {
            'test_name': test_name,
            'test_metadata': self._collect_test_metadata(holdout_df),
            'per_event_metrics': [],
            'timing_info': {},
            'model_internals': {},
            'summary': {}
        }

        # Run predictions with timing
        start_time = time.time()

        logger.info("Running predictions on holdout data...")
        predictions, prediction_timing = self._run_predictions_with_timing(holdout_df)

        total_prediction_time = time.time() - start_time

        results['timing_info'] = {
            'total_time_seconds': total_prediction_time,
            'average_time_per_event_ms': (total_prediction_time / len(holdout_df)) * 1000,
            'per_event_timing_ms': prediction_timing
        }

        logger.info(f"✓ Predictions complete:")
        logger.info(f"  Total time: {total_prediction_time:.2f}s")
        logger.info(f"  Avg per event: {results['timing_info']['average_time_per_event_ms']:.2f}ms")

        # Collect per-event metrics
        logger.info("Collecting per-event metrics...")
        per_event_metrics = self._collect_per_event_metrics(
            holdout_df,
            predictions,
            prediction_timing
        )
        results['per_event_metrics'] = per_event_metrics

        # Compute summary statistics
        logger.info("Computing summary statistics...")
        results['summary'] = self._compute_summary_statistics(per_event_metrics)

        # Collect model internals if available
        if self.collect_model_internals:
            logger.info("Collecting model-specific internals...")
            results['model_internals'] = self._collect_model_internals()

        logger.info(f"✓ Holdout test complete!")
        logger.info(f"=" * 70)

        return results

    def _validate_dataframe(self, df: pd.DataFrame) -> None:
        """
        Validate that dataframe has required columns.

        Args:
            df: Dataframe to validate

        Raises:
            ValueError: If required columns are missing
        """
        missing_cols = [col for col in self.position_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}. "
                f"Available columns: {df.columns.tolist()}"
            )

    def _collect_test_metadata(self, holdout_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Collect metadata about the test configuration.

        Args:
            holdout_df: Holdout test dataframe

        Returns:
            Dictionary with test metadata
        """
        metadata = {
            'ranker_type': type(self.ranker).__name__,
            'num_events': len(holdout_df),
            'top_k': self.k,
            'position_columns': self.position_columns,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        }

        # Add event_id range if available
        if 'event_id' in holdout_df.columns:
            metadata['event_id_range'] = [
                int(holdout_df['event_id'].min()),
                int(holdout_df['event_id'].max())
            ]

        # Add ranker parameters if available
        if hasattr(self.ranker, 'params'):
            metadata['ranker_params'] = self.ranker.params

        return metadata

    def _run_predictions_with_timing(
        self,
        holdout_df: pd.DataFrame
    ) -> Tuple[List[List[int]], List[float]]:
        """
        Run predictions on holdout data with per-event timing.

        Args:
            holdout_df: Holdout test dataframe

        Returns:
            Tuple of (predictions, timing_per_event)
            - predictions: List of lists (each inner list is top-k positions for one event)
            - timing_per_event: List of floats (prediction time in ms for each event)
        """
        predictions = []
        timing_per_event = []

        for idx, row in holdout_df.iterrows():
            # Create single-row dataframe for prediction
            event_df = pd.DataFrame([row])

            # Time the prediction
            if self.collect_timing:
                start = time.time()
                pred = self.ranker.predict_top_k(event_df, k=self.k)
                elapsed_ms = (time.time() - start) * 1000
                timing_per_event.append(elapsed_ms)
            else:
                pred = self.ranker.predict_top_k(event_df, k=self.k)
                timing_per_event.append(None)

            # Extract predictions (numpy array of shape (n_samples, k) or list of lists)
            if isinstance(pred, np.ndarray):
                # Convert numpy array row to list
                predictions.append(pred[0].tolist())
            elif isinstance(pred, list) and len(pred) > 0:
                predictions.append(pred[0])
            else:
                predictions.append([])

        return predictions, timing_per_event

    def _collect_per_event_metrics(
        self,
        holdout_df: pd.DataFrame,
        predictions: List[List[int]],
        timing_per_event: List[float]
    ) -> List[Dict[str, Any]]:
        """
        Collect detailed metrics for each event.

        Args:
            holdout_df: Holdout test dataframe
            predictions: List of predictions (one per event)
            timing_per_event: List of timing measurements (one per event)

        Returns:
            List of dictionaries (one per event) with detailed metrics
        """
        per_event_metrics = []

        for idx, row in holdout_df.iterrows():
            event_idx = len(per_event_metrics)

            # Extract actual positions
            actual_positions = [int(row[col]) for col in self.position_columns]

            # Get predictions for this event
            predicted_positions = predictions[event_idx]

            # Compute wrong predictions count
            wrong_count = self.metrics_collector.compute_single_event(
                actual_positions,
                predicted_positions
            )

            # Compute recall@k (proportion of actual positions in top-k)
            recall = compute_recall_at_k(actual_positions, predicted_positions, self.k)

            # Compute precision@k (proportion of top-k that are correct)
            precision = compute_precision_at_k(actual_positions, predicted_positions, self.k)

            # Compute top-k accuracy
            accuracy = compute_top_k_accuracy(actual_positions, predicted_positions, self.k)

            # Identify which positions were found vs. missed
            predicted_set = set(predicted_positions[:self.k])
            found_positions = [pos for pos in actual_positions if pos in predicted_set]
            missed_positions = [pos for pos in actual_positions if pos not in predicted_set]

            # Build metrics dictionary
            event_metrics = {
                'event_index': event_idx,
                'actual_positions': actual_positions,
                'predicted_top_k': predicted_positions[:self.k],
                'wrong_count': wrong_count,
                'recall_at_k': recall,
                'precision_at_k': precision,
                'accuracy': accuracy,
                'found_positions': found_positions,
                'missed_positions': missed_positions,
            }

            # Add event_id if available
            if 'event_id' in row:
                event_metrics['event_id'] = int(row['event_id'])

            # Add timing if collected
            if timing_per_event[event_idx] is not None:
                event_metrics['prediction_time_ms'] = timing_per_event[event_idx]

            per_event_metrics.append(event_metrics)

        return per_event_metrics

    def _compute_summary_statistics(
        self,
        per_event_metrics: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute summary statistics from per-event metrics.

        Args:
            per_event_metrics: List of per-event metric dictionaries

        Returns:
            Dictionary with summary statistics
        """
        # Extract wrong counts
        wrong_counts = np.array([m['wrong_count'] for m in per_event_metrics])

        # Compute distribution
        distribution = self.metrics_collector.compute_distribution(wrong_counts)

        # Compute aggregate metrics
        recalls = [m['recall_at_k'] for m in per_event_metrics]
        precisions = [m['precision_at_k'] for m in per_event_metrics]
        accuracies = [m['accuracy'] for m in per_event_metrics]

        summary = {
            'total_events': len(per_event_metrics),
            'wrong_predictions_distribution': distribution,
            'average_recall_at_k': float(np.mean(recalls)),
            'average_precision_at_k': float(np.mean(precisions)),
            'average_accuracy': float(np.mean(accuracies)),
            'std_recall_at_k': float(np.std(recalls)),
            'std_precision_at_k': float(np.std(precisions)),
            'std_accuracy': float(np.std(accuracies)),
        }

        # Add timing summary if available
        if 'prediction_time_ms' in per_event_metrics[0]:
            timings = [m['prediction_time_ms'] for m in per_event_metrics]
            summary['timing_summary'] = {
                'mean_ms': float(np.mean(timings)),
                'std_ms': float(np.std(timings)),
                'min_ms': float(np.min(timings)),
                'max_ms': float(np.max(timings)),
                'median_ms': float(np.median(timings)),
            }

        return summary

    def _collect_model_internals(self) -> Dict[str, Any]:
        """
        Collect model-specific internal information (e.g., feature importance).

        Returns:
            Dictionary with model-specific internals
        """
        internals = {}

        # Get ranker type
        ranker_type = type(self.ranker).__name__

        # LGBM Ranker: Extract feature importance
        if ranker_type == 'LGBMRanker' and hasattr(self.ranker, 'model_'):
            try:
                import lightgbm as lgb
                if self.ranker.model_ is not None:
                    feature_importance = self.ranker.model_.feature_importance(importance_type='gain')
                    internals['feature_importance'] = feature_importance.tolist()
                    internals['feature_importance_type'] = 'gain'
            except Exception as e:
                logger.warning(f"Could not extract LGBM feature importance: {e}")

        # Neural Rankers: Track model size and device
        if ranker_type in ['SetTransformerRanker', 'GNNRanker']:
            if hasattr(self.ranker, 'model_'):
                # Count parameters
                total_params = sum(p.numel() for p in self.ranker.model_.parameters())
                trainable_params = sum(
                    p.numel() for p in self.ranker.model_.parameters() if p.requires_grad
                )

                internals['model_size'] = {
                    'total_parameters': total_params,
                    'trainable_parameters': trainable_params,
                }

            # Device info
            if hasattr(self.ranker, 'device'):
                internals['device'] = str(self.ranker.device)

        # Frequency Ranker: Extract frequency statistics
        if ranker_type == 'FrequencyRanker' and hasattr(self.ranker, 'frequency_matrix_'):
            if self.ranker.frequency_matrix_ is not None:
                # Summary statistics about frequency matrix
                internals['frequency_statistics'] = {
                    'shape': self.ranker.frequency_matrix_.shape,
                    'mean_frequency': float(np.mean(self.ranker.frequency_matrix_)),
                    'std_frequency': float(np.std(self.ranker.frequency_matrix_)),
                    'max_frequency': float(np.max(self.ranker.frequency_matrix_)),
                    'min_frequency': float(np.min(self.ranker.frequency_matrix_)),
                }

        return internals

    def save_results(
        self,
        results: Dict[str, Any],
        output_dir: Path,
        prefix: str = 'holdout_test'
    ) -> Dict[str, Path]:
        """
        Save holdout test results to files.

        Args:
            results: Results dictionary from run_holdout_test()
            output_dir: Directory to save results
            prefix: Prefix for output filenames

        Returns:
            Dictionary mapping result types to file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = {}

        # Save summary as JSON
        summary_path = output_dir / f"{prefix}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'test_name': results['test_name'],
                'test_metadata': results['test_metadata'],
                'summary': results['summary'],
                'timing_info': results['timing_info'],
                'model_internals': results['model_internals'],
            }, f, indent=2)
        saved_paths['summary'] = summary_path
        logger.info(f"✓ Saved summary: {summary_path.name}")

        # Save per-event metrics as JSON
        per_event_path = output_dir / f"{prefix}_per_event_metrics.json"
        with open(per_event_path, 'w') as f:
            json.dump(results['per_event_metrics'], f, indent=2)
        saved_paths['per_event_metrics'] = per_event_path
        logger.info(f"✓ Saved per-event metrics: {per_event_path.name}")

        # Save per-event metrics as CSV (easier for analysis)
        per_event_csv_path = output_dir / f"{prefix}_per_event_metrics.csv"
        per_event_df = pd.DataFrame(results['per_event_metrics'])
        # Convert list columns to strings for CSV
        for col in ['actual_positions', 'predicted_top_k', 'found_positions', 'missed_positions']:
            if col in per_event_df.columns:
                per_event_df[col] = per_event_df[col].apply(lambda x: str(x))
        per_event_df.to_csv(per_event_csv_path, index=False)
        saved_paths['per_event_metrics_csv'] = per_event_csv_path
        logger.info(f"✓ Saved per-event metrics CSV: {per_event_csv_path.name}")

        return saved_paths
