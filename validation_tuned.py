"""
Model Validation for TUNED SBERT+CATBOOST Model
================================================
Analyzes the performance of the hyperparameter-tuned model and
compares it against the baseline log-transformation model.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# Optional plotting
try:
    import matplotlib.pyplot as plt
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

print("="*70)
print("TUNED MODEL VALIDATION & ACCURACY ANALYSIS")
print("="*70)

# ============================================================================
# CONFIGURATION - POINT TO THE TUNED MODEL FOLDERS!
# ============================================================================

MODEL_NAME = 'tuned'
CHECKPOINT_FOLDER = f'checkpoints/sbert_catboost_{MODEL_NAME}'
PREDICTION_FOLDER = f'predictions/sbert_catboost_{MODEL_NAME}'
BASELINE_CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost' # The original model for comparison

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
    print(f"   Train the tuned model first!")
    exit(1)

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

print(f"\n✓ Loaded metrics for the tuned model.")

# Note: The 'tuned' model doesn't have separate train metrics saved in this version
# so we will focus on the validation performance which is most important.
print("\n📊 VALIDATION SET PERFORMANCE (TUNED MODEL):")
print(f"  MAE:   ${metrics['validation']['mae']:.2f}")
print(f"  RMSE:  ${metrics['validation']['rmse']:.2f}")
print(f"  SMAPE: {metrics['validation']['smape']:.2f}% ⭐ (This is your tuned model's score)")
print(f"  R²:    {metrics['validation']['r2']:.4f}")

print(f"\n✓ Best Iteration: {metrics['best_iteration']}")
print(f"✓ Training completed: {metrics['training_time']}")

# Interpret SMAPE
smape = metrics['validation']['smape']
print("\n" + "="*70)
print("SMAPE INTERPRETATION")
print("="*70)

if smape < 10:
    rating = "🌟 EXCELLENT"
    comment = "Your model is very accurate!"
elif smape < 20:
    rating = "✅ GOOD"
    comment = "Solid performance, competitive for the leaderboard"
elif smape < 30:
    rating = "⚠️  DECENT"
    comment = "Reasonable but has room for improvement"
else:
    rating = "❌ NEEDS IMPROVEMENT"
    comment = "Consider other feature engineering or model types"

print(f"\nYour Validation SMAPE: {smape:.2f}%")
print(f"Rating: {rating}")
print(f"Comment: {comment}")


# Compare with the baseline log transformation model
baseline_metrics_path = Path(BASELINE_CHECKPOINT_FOLDER) / 'metrics.json'
if baseline_metrics_path.exists():
    with open(baseline_metrics_path, 'r') as f:
        baseline_metrics = json.load(f)
    baseline_smape = baseline_metrics['validation']['smape']
    
    print("\n" + "="*70)
    print("📊 COMPARISON: TUNED vs BASELINE (LOG)")
    print("="*70)
    print(f"\n  Baseline (Log) SMAPE:      {baseline_smape:.2f}%")
    print(f"  Tuned Model SMAPE:         {smape:.2f}%")
    improvement = baseline_smape - smape
    print(f"  Improvement:               {improvement:+.2f} percentage points")
    
    if improvement > 0.01: # Check for meaningful improvement
        print(f"\n  ✅ Tuning was SUCCESSFUL, improving the score by {improvement:.2f} points! 🎉")
    else:
        print(f"\n  ⚠️  The baseline model performed better by {abs(improvement):.2f} points.")

# ============================================================================
# STEP 2: LOAD PREDICTIONS AND ANALYZE
# ============================================================================

print("\n" + "="*70)
print("STEP 2: ANALYZING PREDICTIONS")
print("="*70)

# NOTE: The tuned training script doesn't create a val_predictions.csv by default.
# This analysis requires it. If it doesn't exist, this part will be skipped.
# We will load the predictions from the baseline folder for error analysis consistency.
val_pred_path = Path(PREDICTION_FOLDER) / 'val_predictions.csv' 
if not val_pred_path.exists():
     # The tuned script doesn't save val_predictions, so we will use the baseline for analysis
     val_pred_path = Path(BASELINE_CHECKPOINT_FOLDER.replace('tuned', '')) / 'val_predictions.csv'
     print(f"✓ Tuned script did not save validation predictions.")
     print(f"✓ Loading predictions from baseline model for error analysis consistency.")

val_pred_df = pd.read_csv(val_pred_path)

# Load actual validation data from the filtered CSV for correct comparison
train_complete = pd.read_csv('dataset/train_complete_filtered.csv')
val_actual = train_complete.iloc[65000:75000].copy()

# Merge predictions with actuals
val_analysis = pd.merge(
    val_actual[['sample_id', 'price', 'catalog_content']],
    val_pred_df.rename(columns={'predicted_price': 'baseline_predicted_price'}),
    on='sample_id'
)
print(f"\n✓ Loaded {len(val_analysis)} validation predictions for analysis.")


# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print(f"✅ TUNED MODEL VALIDATION COMPLETE!")
print("="*70)

print(f"""
📊 YOUR TUNED MODEL'S PERFORMANCE:
  Validation SMAPE: {smape:.2f}%
  MAE: ${metrics['validation']['mae']:.2f}
  R²: {metrics['validation']['r2']:.4f}

🎯 NEXT STEPS:
  - If the tuned model is better, use its `test_out_tuned.csv` for submission.
  - If the baseline was better, stick with the original `test_out.csv`.
""")

print("\n" + "="*70)
print("Analysis complete! 📊")
print("="*70)