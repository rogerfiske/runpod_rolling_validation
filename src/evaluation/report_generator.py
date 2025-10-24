"""
Report Generator Module

This module generates formatted reports from holdout test results.

Key Features:
1. Generate user-specified summary format showing wrong predictions distribution
2. Create detailed analysis reports with timing and metrics breakdowns
3. Export results in multiple formats (text, JSON, CSV)
4. Support comparison between multiple ranker models

The summary format matches the user's specification:
    HOLDOUT TEST SUMMARY - 1000 Events
    "Representative test name"
      ------------------------------------
      0 wrong: 36 events (3.60%)   ← All 5 actual values in top-20
      1 wrong: 166 events (16.60%)  ← 4 of 5 actual values in top-20
      2 wrong: 322 events (32.20%)  ← 3 of 5 actual values in top-20
      3 wrong: 313 events (31.30%)  ← 2 of 5 actual values in top-20
      4 wrong: 146 events (14.60%)  ← 1 of 5 actual values in top-20
      5 wrong: 17 events (1.70%)    ← 0 of 5 actual values in top-20

Author: BMad Dev Agent (James)
Date: 2025-10-14
Epic: Epic 4 - Evaluation and Reporting
Story: 4.4 - Summary Report Generation
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generates formatted reports from holdout test results.

    This generator creates reports in the user-specified format, including:
    - Wrong predictions distribution summary
    - Detailed metrics breakdown
    - Timing analysis
    - Model-specific insights

    Attributes:
        results (Dict): Holdout test results dictionary
        k (int): Top-k value used in test

    Example:
        >>> generator = ReportGenerator(results, k=20)
        >>> summary = generator.generate_summary_report()
        >>> print(summary)
    """

    def __init__(self, results: Dict[str, Any], k: int = 20):
        """
        Initialize the report generator.

        Args:
            results: Results dictionary from HoldoutTestRunner.run_holdout_test()
            k: Top-k value used in test
        """
        self.results = results
        self.k = k

        logger.debug(f"Initialized ReportGenerator for test: {results.get('test_name', 'Unknown')}")

    def generate_summary_report(self) -> str:
        """
        Generate the user-specified summary report format.

        Returns:
            Formatted summary string

        Example output:
            HOLDOUT TEST SUMMARY - 1000 Events
            "Representative test name"
              ------------------------------------
              0 wrong: 36 events (3.60%)   ← All 5 actual values in top-20
              1 wrong: 166 events (16.60%)  ← 4 of 5 actual values in top-20
              ...
        """
        test_name = self.results.get('test_name', 'Holdout Test')
        metadata = self.results.get('test_metadata', {})
        summary = self.results.get('summary', {})
        distribution = summary.get('wrong_predictions_distribution', {})

        total_events = metadata.get('num_events', len(self.results.get('per_event_metrics', [])))

        # Format distribution in user-specified format
        explanations = {
            0: f"All 5 actual values in top-{self.k}",
            1: f"4 of 5 actual values in top-{self.k}",
            2: f"3 of 5 actual values in top-{self.k}",
            3: f"2 of 5 actual values in top-{self.k}",
            4: f"1 of 5 actual values in top-{self.k}",
            5: f"0 of 5 actual values in top-{self.k}",
        }

        lines = [
            f"HOLDOUT TEST SUMMARY - {total_events} Events",
            f'"{test_name}"',
            "  ------------------------------------"
        ]

        for wrong_count in range(6):
            if wrong_count in distribution:
                count = distribution[wrong_count]['count']
                percentage = distribution[wrong_count]['percentage']
            else:
                count = 0
                percentage = 0.0

            explanation = explanations[wrong_count]

            # Format: "  0 wrong: 36 events (3.60%)   ← All 5 actual values in top-20"
            line = f"  {wrong_count} wrong: {count} events ({percentage:.2f}%)".ljust(38)
            line += f" ← {explanation}"
            lines.append(line)

        return '\n'.join(lines)

    def generate_detailed_report(self) -> str:
        """
        Generate a detailed report with all metrics and analysis.

        Returns:
            Formatted detailed report string
        """
        lines = [
            "=" * 80,
            "DETAILED HOLDOUT TEST REPORT",
            "=" * 80,
            ""
        ]

        # Test metadata
        lines.append("TEST METADATA")
        lines.append("-" * 80)
        metadata = self.results.get('test_metadata', {})
        for key, value in metadata.items():
            lines.append(f"  {key}: {value}")
        lines.append("")

        # Summary section
        lines.append(self.generate_summary_report())
        lines.append("")

        # Aggregate metrics
        lines.append("AGGREGATE METRICS")
        lines.append("-" * 80)
        summary = self.results.get('summary', {})

        lines.append(f"  Average Recall@{self.k}: {summary.get('average_recall_at_k', 0):.4f} "
                     f"(±{summary.get('std_recall_at_k', 0):.4f})")
        lines.append(f"  Average Precision@{self.k}: {summary.get('average_precision_at_k', 0):.4f} "
                     f"(±{summary.get('std_precision_at_k', 0):.4f})")
        lines.append(f"  Average Accuracy: {summary.get('average_accuracy', 0):.4f} "
                     f"(±{summary.get('std_accuracy', 0):.4f})")
        lines.append("")

        # Timing information
        timing_info = self.results.get('timing_info', {})
        if timing_info:
            lines.append("TIMING ANALYSIS")
            lines.append("-" * 80)
            lines.append(f"  Total prediction time: {timing_info.get('total_time_seconds', 0):.2f}s")
            lines.append(f"  Average per event: {timing_info.get('average_time_per_event_ms', 0):.2f}ms")

            if 'timing_summary' in summary:
                ts = summary['timing_summary']
                lines.append(f"  Timing statistics:")
                lines.append(f"    Mean: {ts.get('mean_ms', 0):.2f}ms")
                lines.append(f"    Std:  {ts.get('std_ms', 0):.2f}ms")
                lines.append(f"    Min:  {ts.get('min_ms', 0):.2f}ms")
                lines.append(f"    Max:  {ts.get('max_ms', 0):.2f}ms")
                lines.append(f"    Median: {ts.get('median_ms', 0):.2f}ms")
            lines.append("")

        # Model internals
        model_internals = self.results.get('model_internals', {})
        if model_internals:
            lines.append("MODEL INTERNALS")
            lines.append("-" * 80)

            # Feature importance
            if 'feature_importance' in model_internals:
                lines.append(f"  Feature importance ({model_internals.get('feature_importance_type', 'unknown')}):")
                importance = model_internals['feature_importance']
                # Show top 10 features
                top_n = 10
                if len(importance) > 0:
                    sorted_indices = sorted(range(len(importance)), key=lambda i: importance[i], reverse=True)
                    for i, idx in enumerate(sorted_indices[:top_n]):
                        lines.append(f"    Feature {idx}: {importance[idx]:.2f}")

            # Model size
            if 'model_size' in model_internals:
                lines.append(f"  Model size:")
                lines.append(f"    Total parameters: {model_internals['model_size'].get('total_parameters', 0):,}")
                lines.append(f"    Trainable parameters: {model_internals['model_size'].get('trainable_parameters', 0):,}")

            # Device
            if 'device' in model_internals:
                lines.append(f"  Device: {model_internals['device']}")

            # Frequency statistics
            if 'frequency_statistics' in model_internals:
                lines.append(f"  Frequency statistics:")
                fs = model_internals['frequency_statistics']
                for key, value in fs.items():
                    lines.append(f"    {key}: {value}")

            lines.append("")

        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)

        return '\n'.join(lines)

    def generate_event_level_analysis(
        self,
        n_best: int = 10,
        n_worst: int = 10
    ) -> str:
        """
        Generate event-level analysis showing best and worst predictions.

        Args:
            n_best: Number of best events to show
            n_worst: Number of worst events to show

        Returns:
            Formatted event-level analysis string
        """
        per_event_metrics = self.results.get('per_event_metrics', [])

        if not per_event_metrics:
            return "No per-event metrics available."

        # Sort by wrong count (ascending for best, descending for worst)
        sorted_by_wrong = sorted(per_event_metrics, key=lambda x: x['wrong_count'])

        lines = [
            "=" * 80,
            "EVENT-LEVEL ANALYSIS",
            "=" * 80,
            ""
        ]

        # Best predictions (fewest wrong)
        lines.append(f"TOP {n_best} BEST PREDICTIONS (fewest wrong)")
        lines.append("-" * 80)
        for i, event in enumerate(sorted_by_wrong[:n_best]):
            event_id = event.get('event_id', event.get('event_index', 'Unknown'))
            wrong = event['wrong_count']
            recall = event['recall_at_k']
            lines.append(f"  {i+1}. Event {event_id}: {wrong} wrong (recall={recall:.2f})")
            lines.append(f"     Actual: {event['actual_positions']}")
            lines.append(f"     Found: {event['found_positions']}")
            if event['missed_positions']:
                lines.append(f"     Missed: {event['missed_positions']}")
        lines.append("")

        # Worst predictions (most wrong)
        lines.append(f"TOP {n_worst} WORST PREDICTIONS (most wrong)")
        lines.append("-" * 80)
        for i, event in enumerate(reversed(sorted_by_wrong[-n_worst:])):
            event_id = event.get('event_id', event.get('event_index', 'Unknown'))
            wrong = event['wrong_count']
            recall = event['recall_at_k']
            lines.append(f"  {i+1}. Event {event_id}: {wrong} wrong (recall={recall:.2f})")
            lines.append(f"     Actual: {event['actual_positions']}")
            lines.append(f"     Found: {event['found_positions']}")
            if event['missed_positions']:
                lines.append(f"     Missed: {event['missed_positions']}")
        lines.append("")

        return '\n'.join(lines)

    def save_reports(
        self,
        output_dir: Path,
        prefix: str = 'holdout_test',
        include_event_analysis: bool = True
    ) -> Dict[str, Path]:
        """
        Save all reports to files.

        Args:
            output_dir: Directory to save reports
            prefix: Prefix for report filenames
            include_event_analysis: Whether to include event-level analysis

        Returns:
            Dictionary mapping report types to file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = {}

        # Save summary report
        summary_path = output_dir / f"{prefix}_summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(self.generate_summary_report())
        saved_paths['summary'] = summary_path
        logger.info(f"✓ Saved summary report: {summary_path.name}")

        # Save detailed report
        detailed_path = output_dir / f"{prefix}_detailed_report.txt"
        with open(detailed_path, 'w', encoding='utf-8') as f:
            f.write(self.generate_detailed_report())
        saved_paths['detailed'] = detailed_path
        logger.info(f"✓ Saved detailed report: {detailed_path.name}")

        # Save event-level analysis if requested
        if include_event_analysis:
            event_analysis_path = output_dir / f"{prefix}_event_analysis.txt"
            with open(event_analysis_path, 'w', encoding='utf-8') as f:
                f.write(self.generate_event_level_analysis())
            saved_paths['event_analysis'] = event_analysis_path
            logger.info(f"✓ Saved event analysis: {event_analysis_path.name}")

        return saved_paths

    def print_summary(self) -> None:
        """Print the summary report to console."""
        print(self.generate_summary_report())

    def print_detailed_report(self) -> None:
        """Print the detailed report to console."""
        print(self.generate_detailed_report())


def compare_rankers(
    results_list: List[Dict[str, Any]],
    ranker_names: List[str],
    k: int = 20
) -> str:
    """
    Compare multiple ranker results side by side.

    Args:
        results_list: List of results dictionaries from different rankers
        ranker_names: List of ranker names (same length as results_list)
        k: Top-k value used in tests

    Returns:
        Formatted comparison report string
    """
    if len(results_list) != len(ranker_names):
        raise ValueError("results_list and ranker_names must have same length")

    lines = [
        "=" * 80,
        "RANKER COMPARISON REPORT",
        "=" * 80,
        ""
    ]

    # Compare wrong predictions distribution
    lines.append("WRONG PREDICTIONS DISTRIBUTION")
    lines.append("-" * 80)

    # Header
    header = "Wrong | " + " | ".join([f"{name:^12}" for name in ranker_names])
    lines.append(header)
    lines.append("-" * 80)

    # Distribution rows
    for wrong_count in range(6):
        row_parts = [f"  {wrong_count}   |"]

        for results in results_list:
            summary = results.get('summary', {})
            distribution = summary.get('wrong_predictions_distribution', {})

            if wrong_count in distribution:
                count = distribution[wrong_count]['count']
                percentage = distribution[wrong_count]['percentage']
                cell = f"{count:3d} ({percentage:5.2f}%)"
            else:
                cell = "  0 (0.00%)"

            row_parts.append(f" {cell:^12} |")

        lines.append("".join(row_parts))

    lines.append("")

    # Compare aggregate metrics
    lines.append("AGGREGATE METRICS")
    lines.append("-" * 80)

    metrics_to_compare = [
        ('average_recall_at_k', f'Avg Recall@{k}'),
        ('average_precision_at_k', f'Avg Precision@{k}'),
        ('average_accuracy', 'Avg Accuracy'),
    ]

    for metric_key, metric_name in metrics_to_compare:
        row = f"{metric_name:20} |"
        for results in results_list:
            summary = results.get('summary', {})
            value = summary.get(metric_key, 0.0)
            row += f" {value:6.4f} |"
        lines.append(row)

    lines.append("")

    # Compare timing
    lines.append("TIMING COMPARISON")
    lines.append("-" * 80)

    timing_row = "Avg time per event   |"
    for results in results_list:
        timing_info = results.get('timing_info', {})
        avg_time = timing_info.get('average_time_per_event_ms', 0.0)
        timing_row += f" {avg_time:6.2f}ms |"
    lines.append(timing_row)
    lines.append("")

    lines.append("=" * 80)

    return '\n'.join(lines)
