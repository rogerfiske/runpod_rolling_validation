"""
Proper Rolling Validation - No Data Leakage

Tests model performance on last 1000 events (10587-11586) using
sequential retraining methodology:

For each event i in [10587, 11586]:
  1. Train on events [1, i-1]
  2. Predict event i
  3. Validate against actual
  4. Record results

This mimics real-world usage where we retrain with each new event.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json
from datetime import datetime

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.imputation.amplitude_embedding import AmplitudeEmbedding
from src.imputation.angle_encoding import AngleEncoding
from src.imputation.graph_cycle_encoding import GraphCycleEncoding
from src.imputation.density_matrix import DensityMatrixEmbedding
from src.modeling.rankers.lgbm_ranker import LGBMRanker

print("="*80)
print("ROLLING VALIDATION - LAST 1000 EVENTS")
print("="*80)
print()
print("Methodology:")
print("  - Test events: 10587-11586 (1000 events)")
print("  - For each event i:")
print("    1. Train on events 1 to (i-1)")
print("    2. Predict event i")
print("    3. Validate and record")
print("  - This ensures NO data leakage")
print()

# Configuration
START_EVENT = 10587
END_EVENT = 11586
RETRAIN_INTERVAL = 10  # Retrain every N events (for speed)

# Load raw data
csv_path = project_root / 'data' / 'raw' / 'c5_Matrix.csv'
print(f"Loading: {csv_path}")
raw_data = pd.read_csv(csv_path)
print(f"  Total events: {len(raw_data)}")
print()

# Define imputers
imputers = {
    'amplitude': AmplitudeEmbedding(
        name="amplitude_embedding",
        normalization="uniform",
        include_probability_features=True,
        include_proximity_features=True
    ),
    'angle_encoding': AngleEncoding(
        name="angle_encoding",
        include_proximity_features=True
    ),
    'graph_cycle': GraphCycleEncoding(
        name="graph_cycle_encoding",
        n_harmonics=20,
        include_proximity_features=True
    ),
    'density_matrix': DensityMatrixEmbedding(
        name="density_matrix_optimized",
        include_proximity_features=True
    )
}

# Track results
results = {
    'methodology': 'Rolling validation with sequential retraining',
    'test_range': f'{START_EVENT}-{END_EVENT}',
    'retrain_interval': RETRAIN_INTERVAL,
    'individual_models': {},
    'ensemble': {},
    'per_event_results': []
}

qv_cols = [f'QV_{i}' for i in range(1, 40)]

# Initialize models (will be retrained)
models = {}
for method_name in imputers.keys():
    models[method_name] = LGBMRanker()
    results['individual_models'][method_name] = {
        'predictions': [],
        'wrong_counts': [],
        'recall_scores': []
    }

results['ensemble']['predictions'] = []
results['ensemble']['wrong_counts'] = []
results['ensemble']['recall_scores'] = []

print("="*80)
print("ROLLING VALIDATION LOOP")
print("="*80)
print()

last_train_event = None

for event_id in range(START_EVENT, END_EVENT + 1):
    event_idx = event_id - 1  # 0-indexed

    # Check if we need to retrain
    should_retrain = (last_train_event is None) or ((event_id - START_EVENT) % RETRAIN_INTERVAL == 0)

    if should_retrain:
        train_end = event_id - 1
        print(f"Event {event_id}: Retraining on events 1-{train_end}...")

        # Prepare training data for each method
        train_data = {}
        for method_name, imputer in imputers.items():
            # Get training subset
            train_raw = raw_data[raw_data['event-ID'] <= train_end].copy()

            # Fit and transform
            imputer.fit(train_raw)
            features = imputer.transform(train_raw)

            # Create DataFrame
            feature_names = [f'feat_{i}' for i in range(features.shape[1])]
            features_df = pd.DataFrame(features, columns=feature_names)
            features_df.insert(0, 'event-ID', train_raw['event-ID'].values)

            # Add q_cols
            qv_data_train = train_raw[qv_cols].values
            for idx in range(len(qv_data_train)):
                winners = np.where(qv_data_train[idx] == 1)[0] + 1
                for q_idx in range(5):
                    col_name = f'q_{q_idx+1}'
                    if col_name not in features_df.columns:
                        features_df[col_name] = 0
                    features_df.at[idx, col_name] = winners[q_idx] if q_idx < len(winners) else 0

            # Add QV columns (for evaluation, NOT features - already excluded by lgbm_ranker)
            for i in range(1, 40):
                features_df[f'QV_{i}'] = train_raw[f'QV_{i}'].values

            train_data[method_name] = features_df

            # Train model
            models[method_name].fit(features_df)

        last_train_event = train_end
        print(f"  Models retrained on {train_end} events")

    # Prepare test data for event_id
    test_raw = raw_data[raw_data['event-ID'] == event_id].copy()
    true_winners = set(np.where(test_raw[qv_cols].values[0] == 1)[0] + 1)

    # Get predictions from each model
    individual_preds = {}
    for method_name, imputer in imputers.items():
        # Transform test event
        features = imputer.transform(test_raw)
        feature_names = [f'feat_{i}' for i in range(features.shape[1])]
        features_df = pd.DataFrame(features, columns=feature_names)
        features_df.insert(0, 'event-ID', test_raw['event-ID'].values)

        # Add q_cols (dummy values, not used for prediction)
        for q_idx in range(5):
            features_df[f'q_{q_idx+1}'] = 0

        # Add QV columns (dummy, not used as features)
        for i in range(1, 40):
            features_df[f'QV_{i}'] = 0

        # Predict
        top20 = models[method_name].predict_top_k(features_df, k=20)[0]
        individual_preds[method_name] = top20

        # Evaluate
        found = len(set(top20) & true_winners)
        wrong = 5 - found
        recall = found / 5.0

        results['individual_models'][method_name]['predictions'].append(top20.tolist())
        results['individual_models'][method_name]['wrong_counts'].append(wrong)
        results['individual_models'][method_name]['recall_scores'].append(recall)

    # Ensemble voting
    position_votes = np.zeros(39, dtype=int)
    for method_name, top20 in individual_preds.items():
        for pos in top20:
            position_votes[pos - 1] += 1

    ensemble_top20 = (np.argsort(position_votes)[-20:][::-1] + 1).tolist()
    ens_found = len(set(ensemble_top20) & true_winners)
    ens_wrong = 5 - ens_found
    ens_recall = ens_found / 5.0

    results['ensemble']['predictions'].append(ensemble_top20)
    results['ensemble']['wrong_counts'].append(ens_wrong)
    results['ensemble']['recall_scores'].append(ens_recall)

    # Record per-event result
    results['per_event_results'].append({
        'event_id': event_id,
        'true_winners': list(true_winners),
        'individual': {method: individual_preds[method].tolist() for method in imputers.keys()},
        'ensemble': ensemble_top20,
        'ens_wrong': ens_wrong
    })

    if (event_id - START_EVENT + 1) % 100 == 0:
        print(f"  Processed {event_id - START_EVENT + 1}/1000 events...")

print()
print("="*80)
print("ROLLING VALIDATION COMPLETE")
print("="*80)
print()

# Compute summary statistics
print("SUMMARY STATISTICS")
print("="*80)
print()

for method_name in imputers.keys():
    wrong_counts = results['individual_models'][method_name]['wrong_counts']
    recall_scores = results['individual_models'][method_name]['recall_scores']

    avg_recall = np.mean(recall_scores) * 100
    perfect = sum(1 for w in wrong_counts if w == 0)

    print(f"{method_name.upper().replace('_', ' ')}:")
    print(f"  Avg Recall@20: {avg_recall:.2f}%")
    print(f"  Perfect (0 wrong): {perfect}/1000 ({perfect/10:.1f}%)")

    for w in range(6):
        count = sum(1 for wrong in wrong_counts if wrong == w)
        print(f"    {w} wrong: {count:4d} events ({count/10:.1f}%)")
    print()

# Ensemble summary
ens_wrong_counts = results['ensemble']['wrong_counts']
ens_recall_scores = results['ensemble']['recall_scores']

avg_ens_recall = np.mean(ens_recall_scores) * 100
ens_perfect = sum(1 for w in ens_wrong_counts if w == 0)

print("ENSEMBLE (Voting):")
print(f"  Avg Recall@20: {avg_ens_recall:.2f}%")
print(f"  Perfect (0 wrong): {ens_perfect}/1000 ({ens_perfect/10:.1f}%)")

for w in range(6):
    count = sum(1 for wrong in ens_wrong_counts if wrong == w)
    print(f"    {w} wrong: {count:4d} events ({count/10:.1f}%)")
print()

# Save results
output_dir = project_root / 'production' / 'reports' / 'rolling_validation'
output_dir.mkdir(parents=True, exist_ok=True)

summary_path = output_dir / 'rolling_validation_1000_events.json'
with open(summary_path, 'w') as f:
    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    json.dump(results, f, indent=2, default=convert)

print(f"Results saved: {summary_path}")
print()
print("="*80)
print("This is the TRUE performance metric - no data leakage!")
print("="*80)
