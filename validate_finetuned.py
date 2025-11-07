"""
Model Validation for FINE-TUNED SBERT+CATBOOST Model
=====================================================
Analyzes the performance of the fine-tuned model and compares
it against the previous 'tuned' model to measure improvement.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

print("="*70)
print("FINE-TUNED MODEL VALIDATION & ACCURACY ANALYSIS")
print("="*70)

# ============================================================================
# CONFIGURATION - POINT TO THE FINE-TUNED MODEL FOLDERS!
# ============================================================================

MODEL_NAME = 'finetuned'
CHECKPOINT_FOLDER = f'checkpoints/sbert_catboost_{MODEL_NAME}'
PREDICTION_FOLDER = f'predictions/sbert_catboost_{MODEL_NAME}'
PREVIOUS_BEST_CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_tuned' # The 'tuned' model for comparison

print(f"\n🔍 Analyzing model: {MODEL_NAME.upper()}")
print(f"📁 Checkpoint folder: {CHECKPOINT_FOLDER}")
print(f"📁 Prediction folder: {PREDICTION_FOLDER}")

# ============================================================================
# STEP 1: LOAD METRICS FROM TRAINING
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINING METRICS")
print("="*70)

metrics_path = Path(CHECKPOINT_FOLDER) / 'metrics.json'

if not metrics_path.exists():
    print(f"❌ Metrics file not found at {metrics_path}")
    print(f"   Train the fine-tuned model first!")
    exit(1)

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

print(f"\n✓ Loaded metrics for the fine-tuned model.")

# Display validation performance
smape = metrics['validation']['smape']
print("\n📊 VALIDATION SET PERFORMANCE (FINE-TUNED MODEL):")
print(f"  SMAPE: {smape:.4f}% ⭐ (This is your final model's score)")
print(f"\n✓ Best Iteration: {metrics['best_iteration']}")
print(f"✓ Training completed: {metrics['training_time']}")


# Compare with the previous best model ('tuned')
previous_best_metrics_path = Path(PREVIOUS_BEST_CHECKPOINT_FOLDER) / 'metrics.json'
if previous_best_metrics_path.exists():
    with open(previous_best_metrics_path, 'r') as f:
        previous_best_metrics = json.load(f)
    previous_best_smape = previous_best_metrics['validation']['smape']

    print("\n" + "="*70)
    print("📊 COMPARISON: FINE-TUNED vs. PREVIOUSLY-TUNED")
    print("="*70)
    print(f"\n  Previously Tuned SMAPE:    {previous_best_smape:.4f}%")
    print(f"  Fine-Tuned Model SMAPE:    {smape:.4f}%")
    improvement = previous_best_smape - smape
    print(f"  Improvement:               {improvement:+.4f} percentage points")

    if improvement > 0.01:
        print(f"\n  ✅ Fine-tuning was SUCCESSFUL, improving the score by {improvement:.4f} points! 🎉")
    else:
        print(f"\n  ⚠️  The previous 'tuned' model performed better or the same.")

else:
    print("\nCould not find metrics for the 'tuned' model to compare against.")


# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print(f"✅ FINE-TUNED MODEL VALIDATION COMPLETE!")
print("="*70)

print(f"""
📊 YOUR FINE-TUNED MODEL'S FINAL PERFORMANCE:
  Validation SMAPE: {smape:.4f}%

🎯 NEXT STEPS:
  - If this fine-tuned model is your best one yet, use its `test_out_finetuned.csv` for your submission.
  - If a previous model was better, stick with that one.
""")

print("\n" + "="*70)
print("Analysis complete! 📊")
print("="*70)