"""
Model Validation for Holdout-Tuned Model
=========================================
Analyzes the performance of the model that was trained on 65k rows
and validated on the final 10k holdout set.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

print("="*70)
print("HOLDOUT-TUNED MODEL VALIDATION & ACCURACY ANALYSIS")
print("="*70)

# --- CONFIGURATION: Point to the holdout experiment folders ---
CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_holdout_tuned'
PREDICTION_FOLDER = 'predictions/sbert_catboost_holdout_tuned'
MODEL_NAME = 'Holdout-Tuned'

print(f"\nAnalyzing model: {MODEL_NAME}")
print(f"Loading data from: {PREDICTION_FOLDER}")

# --- STEP 1: LOAD METRICS AND PREDICTIONS ---
print("\n" + "="*70)
print("STEP 1: LOADING RESULTS FROM TRAINING")
print("="*70)

metrics_path = Path(CHECKPOINT_FOLDER) / 'metrics.json'
predictions_path = Path(PREDICTION_FOLDER) / 'holdout_predictions.csv'

if not metrics_path.exists() or not predictions_path.exists():
    print(f"❌ Required files not found in the specified folders.")
    print(f"   Please run 'train_and_validate_on_holdout.py' first.")
    exit(1)

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

val_analysis = pd.read_csv(predictions_path)
print(f"✓ Loaded {len(val_analysis)} holdout predictions.")

smape = metrics['holdout_metrics']['smape']
print("\nHOLDOUT SET PERFORMANCE:")
print(f"  SMAPE: {smape:.4f}%  (This is the most reliable estimate of your final model's score)")
print(f"  MAE:   ${metrics['holdout_metrics']['mae']:.2f}")
print(f"  R²:    {metrics['holdout_metrics']['r2']:.4f}")
print(f"\n✓ Best Iteration during training: {metrics['best_iteration']}")


# --- FINAL SUMMARY ---
print("\n" + "="*70)
print("✅ Analysis of Your Best Testable Model is Complete!")
print("="*70)