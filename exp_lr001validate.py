"""
Validation Script for Experiment: LR=0.01, Iter=8000
=====================================================
Loads the metrics from the 'lr001_iter8000' experiment
and displays the final validation SMAPE score.
"""

import json
from pathlib import Path

print("="*70)
print("VALIDATION SCRIPT FOR LR=0.01 EXPERIMENT")
print("="*70)

# ============================================================================
# CONFIGURATION - Point to the correct experiment folder
# ============================================================================

CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_exp_lr001_iter8000'
PREVIOUS_BEST_CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_finetuned' # Your previous best model

print(f"\n🔍 Analyzing model from: {CHECKPOINT_FOLDER}")

# ============================================================================
# STEP 1: LOAD METRICS FROM TRAINING
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING METRICS")
print("="*70)

metrics_path = Path(CHECKPOINT_FOLDER) / 'metrics.json'

if not metrics_path.exists():
    print(f"❌ Metrics file not found at {metrics_path}")
    print(f"   Train the 'lr001_iter8000' model first!")
    exit(1)

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

# Extract the validation SMAPE score
val_smape = metrics['validation']['smape']

print("\n📊 VALIDATION SET PERFORMANCE:")
print(f"  SMAPE: {val_smape:.4f}% ⭐ (This is the score for this experiment)")
print(f"  MAE:   ${metrics['validation']['mae']:.2f}")
print(f"  R²:    {metrics['validation']['r2']:.4f}")
print(f"\n✓ Best Iteration: {metrics['best_iteration']}")

# ============================================================================
# STEP 2: COMPARE WITH PREVIOUS BEST MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 2: COMPARISON WITH PREVIOUS BEST")
print("="*70)

previous_best_metrics_path = Path(PREVIOUS_BEST_CHECKPOINT_FOLDER) / 'metrics.json'
if previous_best_metrics_path.exists():
    with open(previous_best_metrics_path, 'r') as f:
        previous_best_metrics = json.load(f)
    # Assuming the 'finetuned' model was the previous best
    previous_best_smape = previous_best_metrics.get('validation', {}).get('smape', 50.7102) # Fallback to known score

    print(f"\n  Previous Best (Finetuned): {previous_best_smape:.4f}% SMAPE")
    print(f"  This Experiment (LR=0.01): {val_smape:.4f}% SMAPE")
    improvement = previous_best_smape - val_smape
    print(f"  -------------------------------------------")
    print(f"  Change:                    {improvement:+.4f} percentage points")

    if improvement > 0.01:
        print(f"\n  ✅ SUCCESS! This experiment is the new best model! 🎉")
    else:
        print(f"\n  ⚠️  The previous model performed better or about the same.")
else:
    print("\nCould not find metrics for the previous 'finetuned' model to compare against.")


print("\n" + "="*70)
print("✅ VALIDATION COMPLETE!")
print("="*70)