"""
Model Validation for Holdout-Tuned Model
=========================================
Analyzes the performance of the model that was trained on 65k rows
and validated on the final 10k holdout set.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

print("="*70)
print("HOLDOUT-TUNED MODEL VALIDATION & ACCURACY ANALYSIS")
print("="*70)

# ============================================================================
# CONFIGURATION - Point to the correct experiment folders
# ============================================================================
CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_final_model'
PREDICTION_FOLDER = 'predictions/sbert_catboost_final_model'
MODEL_NAME = 'Holdout-Tuned'
print(f"\nAnalyzing model: {MODEL_NAME}")
print(f"Loading data from: {PREDICTION_FOLDER}")


# ============================================================================
# STEP 1: LOAD METRICS AND PREDICTIONS
# ============================================================================
print("\n" + "="*70)
print("STEP 1: LOADING RESULTS FROM TRAINING")
print("="*70)

metrics_path = Path(CHECKPOINT_FOLDER) / 'metrics.json'
predictions_path = Path(PREDICTION_FOLDER) / 'test_out_final.csv'

if not metrics_path.exists() or not predictions_path.exists():
    print(f"❌ Required files not found in {CHECKPOINT_FOLDER} or {PREDICTION_FOLDER}")
    print(f"   Please run 'train_and_validate_on_holdout.py' first.")
    exit(1)

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

# This file already contains actual and predicted prices
val_analysis = pd.read_csv(predictions_path)
print(f"✓ Loaded {len(val_analysis)} holdout predictions.")

smape = metrics['holdout_metrics']['smape']
print("\nHOLDOUT SET PERFORMANCE:")
print(f"  SMAPE: {smape:.2f}%  (This is your model's score on unseen data)")
print(f"  MAE:   ${metrics['holdout_metrics']['mae']:.2f}")
print(f"  R²:    {metrics['holdout_metrics']['r2']:.4f}")
print(f"\n✓ Best Iteration during training: {metrics['best_iteration']}")


# ============================================================================
# STEP 2: DETAILED ERROR ANALYSIS
# ============================================================================
print("\n" + "="*70)
print("STEP 2: DETAILED ERROR ANALYSIS")
print("="*70)

# Calculate error columns
val_analysis['error'] = val_analysis['predicted_price'] - val_analysis['actual_price']
val_analysis['abs_error'] = np.abs(val_analysis['error'])
val_analysis['pct_error'] = (val_analysis['abs_error'] / val_analysis['actual_price']) * 100

print("\n📊 ERROR STATISTICS:")
print(f"  Mean Error: ${val_analysis['error'].mean():.2f}")
print(f"  Median Absolute Error: ${val_analysis['abs_error'].median():.2f}")
print(f"  90th Percentile Error: ${val_analysis['abs_error'].quantile(0.9):.2f}")
print(f"  Max Error: ${val_analysis['abs_error'].max():.2f}")

print("\n📊 PERCENTAGE ERROR:")
print(f"  % predictions within 10% of actual: {(val_analysis['pct_error'] < 10).sum() / len(val_analysis) * 100:.1f}%")
print(f"  % predictions within 20% of actual: {(val_analysis['pct_error'] < 20).sum() / len(val_analysis) * 100:.1f}%")
print(f"  % predictions within 50% of actual: {(val_analysis['pct_error'] < 50).sum() / len(val_analysis) * 100:.1f}%")


# ============================================================================
# STEP 3: BEST AND WORST PREDICTIONS
# ============================================================================
print("\n" + "="*70)
print("STEP 3: BEST & WORST PREDICTIONS")
print("="*70)

# We need the catalog_content for this part
df_full = pd.read_csv('dataset/train_complete_filtered.csv')
val_analysis = pd.merge(val_analysis, df_full[['sample_id', 'catalog_content']], on='sample_id', how='left')

# Best predictions (smallest error)
best_preds = val_analysis.nsmallest(5, 'abs_error')
print("\n✅ TOP 5 BEST PREDICTIONS:")
for _, row in best_preds.iterrows():
    print(f"\n  Sample ID: {row['sample_id']}")
    print(f"    Actual: ${row['actual_price']:.2f}")
    print(f"    Predicted: ${row['predicted_price']:.2f}")
    print(f"    Error: ${row['error']:.2f}")
    print(f"    Product: {str(row['catalog_content'])[:80]}...")

# Worst predictions (largest error)
worst_preds = val_analysis.nlargest(5, 'abs_error')
print("\n❌ TOP 5 WORST PREDICTIONS:")
for _, row in worst_preds.iterrows():
    print(f"\n  Sample ID: {row['sample_id']}")
    print(f"    Actual: ${row['actual_price']:.2f}")
    print(f"    Predicted: ${row['predicted_price']:.2f}")
    print(f"    Error: ${row['error']:.2f} ({row['pct_error']:.1f}%)")
    print(f"    Product: {str(row['catalog_content'])[:80]}...")


# ============================================================================
# STEP 4: VISUALIZATIONS AND SAVING
# ============================================================================
print("\n" + "="*70)
print("STEP 4: SAVING ANALYSIS & PLOTS")
print("="*70)

# Save full analysis CSV
analysis_path = Path(PREDICTION_FOLDER) / 'validation_analysis.csv'
val_analysis.to_csv(analysis_path, index=False)
print(f"\n✓ Saved detailed analysis to: {analysis_path}")

# Save summary JSON
summary_path = Path(PREDICTION_FOLDER) / 'validation_summary.json'
with open(summary_path, 'w') as f:
    json.dump(metrics, f, indent=4)
print(f"✓ Saved summary metrics to: {summary_path}")

# Create and save plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'{MODEL_NAME} Model Performance on Holdout Set', fontsize=16, fontweight='bold')

    # Plot 1: Actual vs Predicted
    axes[0, 0].scatter(val_analysis['actual_price'], val_analysis['predicted_price'], alpha=0.3, s=10)
    axes[0, 0].plot([0, val_analysis['actual_price'].max()], [0, val_analysis['actual_price'].max()], 'r--', lw=2, label='Perfect')
    axes[0, 0].set_title('Actual vs. Predicted Prices')
    axes[0, 0].set_xlabel('Actual Price ($)')
    axes[0, 0].set_ylabel('Predicted Price ($)')
    axes[0, 0].legend()

    # Plot 2: Error Distribution
    sns.histplot(val_analysis['error'], bins=50, kde=True, ax=axes[0, 1])
    axes[0, 1].axvline(x=0, color='r', linestyle='--')
    axes[0, 1].set_title('Prediction Error Distribution')
    axes[0, 1].set_xlabel('Error ($) = Predicted - Actual')

    # Plot 3: Price Distributions
    sns.kdeplot(val_analysis['actual_price'], ax=axes[1, 0], label='Actual', color='blue', fill=True)
    sns.kdeplot(val_analysis['predicted_price'], ax=axes[1, 0], label='Predicted', color='orange', fill=True)
    axes[1, 0].set_title('Distribution of Prices')
    axes[1, 0].set_xlabel('Price ($)')
    axes[1, 0].legend()

    # Plot 4: Percentage Error
    sns.histplot(val_analysis['pct_error'].clip(0, 200), bins=50, kde=True, ax=axes[1, 1], color='green')
    axes[1, 1].set_title('Percentage Error Distribution (Clipped at 200%)')
    axes[1, 1].set_xlabel('Percentage Error (%)')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = Path(PREDICTION_FOLDER) / 'validation_plots.png'
    plt.savefig(plot_path, dpi=300)
    print(f"✓ Saved plots to: {plot_path}")

except Exception as e:
    print(f"\n⚠️ Could not create plots: {e}")


print("\n" + "="*70)
print("✅ Analysis of Holdout-Tuned Model Complete!")
print("="*70)