"""
Model Validation for QUANTILE TRANSFORMATION Model
===================================================
Analyzes model performance specifically for the quantile model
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
print("QUANTILE MODEL VALIDATION & ACCURACY ANALYSIS")
print("="*70)

# ============================================================================
# CONFIGURATION - POINT TO QUANTILE MODEL!
# ============================================================================

MODEL_NAME = 'quantile'  # Change this to compare different models
CHECKPOINT_FOLDER = f'checkpoints/sbert_catboost_{MODEL_NAME}'
PREDICTION_FOLDER = f'predictions/sbert_catboost_{MODEL_NAME}'

print(f"\n🔍 Analyzing model: {MODEL_NAME.upper()}")
print(f"📁 Checkpoint folder: {CHECKPOINT_FOLDER}")
print(f"📁 Prediction folder: {PREDICTION_FOLDER}")

# ============================================================================
# STEP 1: LOAD METRICS FROM TRAINING
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINING METRICS")
print("="*70)

metrics_path = f'{CHECKPOINT_FOLDER}/metrics.json'

if not Path(metrics_path).exists():
    print(f"❌ Metrics file not found at {metrics_path}")
    print(f"   Train the quantile model first!")
    exit(1)

with open(metrics_path, 'r') as f:
    metrics = json.load(f)

print(f"\n✓ Loaded metrics for: {metrics.get('transformation', 'unknown')} transformation")

print("\n📊 TRAINING SET PERFORMANCE:")
print(f"  MAE:   ${metrics['train']['mae']:.2f}")
print(f"  RMSE:  ${metrics['train']['rmse']:.2f}")
print(f"  SMAPE: {metrics['train']['smape']:.2f}%")
print(f"  R²:    {metrics['train']['r2']:.4f}")

print("\n📊 VALIDATION SET PERFORMANCE:")
print(f"  MAE:   ${metrics['validation']['mae']:.2f}")
print(f"  RMSE:  ${metrics['validation']['rmse']:.2f}")
print(f"  SMAPE: {metrics['validation']['smape']:.2f}% ⭐ (This is your quantile model's score)")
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
    comment = "Consider feature engineering or ensemble methods"

print(f"\nYour Validation SMAPE: {smape:.2f}%")
print(f"Rating: {rating}")
print(f"Comment: {comment}")

print("\n📈 SMAPE Scale (Competition):")
print("  0-10%:  Excellent (Top performers)")
print("  10-20%: Good (Competitive)")
print("  20-30%: Decent (Needs improvement)")
print("  30%+:   Needs work")

# Compare with log transformation if available
log_metrics_path = 'checkpoints/sbert_catboost/metrics.json'
if Path(log_metrics_path).exists():
    with open(log_metrics_path, 'r') as f:
        log_metrics = json.load(f)
    log_smape = log_metrics['validation']['smape']
    
    print("\n" + "="*70)
    print("📊 COMPARISON: QUANTILE vs LOG TRANSFORMATION")
    print("="*70)
    print(f"\n  Log Transformation SMAPE:    {log_smape:.2f}%")
    print(f"  Quantile Transformation SMAPE: {smape:.2f}%")
    improvement = log_smape - smape
    print(f"  Improvement:                  {improvement:+.2f} percentage points")
    
    if improvement > 0:
        print(f"\n  ✅ Quantile is BETTER by {improvement:.2f} points! 🎉")
    else:
        print(f"\n  ⚠️  Log transformation was better by {abs(improvement):.2f} points")

# ============================================================================
# STEP 2: LOAD PREDICTIONS AND ANALYZE
# ============================================================================

print("\n" + "="*70)
print("STEP 2: ANALYZING PREDICTIONS")
print("="*70)

val_pred_path = f'{PREDICTION_FOLDER}/val_predictions.csv'
if not Path(val_pred_path).exists():
    print(f"❌ Validation predictions not found at {val_pred_path}")
    exit(1)

val_pred_df = pd.read_csv(val_pred_path)

# Load actual validation data
train_complete = pd.read_csv('dataset/train_complete.csv')
val_actual = train_complete.iloc[65000:75000].copy()

# Merge predictions with actuals
val_analysis = pd.merge(
    val_actual[['sample_id', 'price', 'catalog_content']],
    val_pred_df,
    on='sample_id'
)

val_analysis['error'] = val_analysis['predicted_price'] - val_analysis['price']
val_analysis['abs_error'] = np.abs(val_analysis['error'])
val_analysis['pct_error'] = (val_analysis['abs_error'] / val_analysis['price']) * 100

print(f"\n✓ Loaded {len(val_analysis)} validation predictions")

# ============================================================================
# STEP 3: ERROR ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("STEP 3: ERROR ANALYSIS")
print("="*70)

print("\n📊 ERROR STATISTICS:")
print(f"  Mean Error: ${val_analysis['error'].mean():.2f}")
print(f"  Median Absolute Error: ${val_analysis['abs_error'].median():.2f}")
print(f"  90th Percentile Error: ${val_analysis['abs_error'].quantile(0.9):.2f}")
print(f"  Max Error: ${val_analysis['abs_error'].max():.2f}")

print("\n📊 PERCENTAGE ERROR:")
print(f"  Mean: {val_analysis['pct_error'].mean():.2f}%")
print(f"  Median: {val_analysis['pct_error'].median():.2f}%")
print(f"  % predictions within 10% of actual: {(val_analysis['pct_error'] < 10).sum() / len(val_analysis) * 100:.1f}%")
print(f"  % predictions within 20% of actual: {(val_analysis['pct_error'] < 20).sum() / len(val_analysis) * 100:.1f}%")
print(f"  % predictions within 50% of actual: {(val_analysis['pct_error'] < 50).sum() / len(val_analysis) * 100:.1f}%")

# ============================================================================
# STEP 4: BEST AND WORST PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 4: BEST & WORST PREDICTIONS")
print("="*70)

best_preds = val_analysis.nsmallest(5, 'abs_error')
print("\n✅ TOP 5 BEST PREDICTIONS:")
for idx, row in best_preds.iterrows():
    print(f"\n  Sample ID: {row['sample_id']}")
    print(f"    Actual: ${row['price']:.2f}")
    print(f"    Predicted: ${row['predicted_price']:.2f}")
    print(f"    Error: ${row['error']:.2f}")
    print(f"    Product: {row['catalog_content'][:80]}...")

worst_preds = val_analysis.nlargest(5, 'abs_error')
print("\n❌ TOP 5 WORST PREDICTIONS:")
for idx, row in worst_preds.iterrows():
    print(f"\n  Sample ID: {row['sample_id']}")
    print(f"    Actual: ${row['price']:.2f}")
    print(f"    Predicted: ${row['predicted_price']:.2f}")
    print(f"    Error: ${row['error']:.2f} ({row['pct_error']:.1f}%)")
    print(f"    Product: {row['catalog_content'][:80]}...")

# ============================================================================
# STEP 5: PREDICTION DISTRIBUTION
# ============================================================================

print("\n" + "="*70)
print("STEP 5: PREDICTION DISTRIBUTION")
print("="*70)

print("\n📊 ACTUAL PRICE DISTRIBUTION:")
print(val_analysis['price'].describe())

print("\n📊 PREDICTED PRICE DISTRIBUTION:")
print(val_analysis['predicted_price'].describe())

print("\n🔍 QUALITY CHECKS:")

neg_count = (val_analysis['predicted_price'] <= 0).sum()
if neg_count > 0:
    print(f"  ⚠️  WARNING: {neg_count} negative predictions found!")
else:
    print(f"  ✅ No negative predictions")

unrealistic = ((val_analysis['predicted_price'] < 0.1) | (val_analysis['predicted_price'] > 1000)).sum()
if unrealistic > 0:
    print(f"  ⚠️  {unrealistic} predictions are unrealistic (<$0.10 or >$1000)")
else:
    print(f"  ✅ All predictions are realistic")

# Model bias
mean_actual = val_analysis['price'].mean()
mean_pred = val_analysis['predicted_price'].mean()
bias = mean_pred - mean_actual
bias_pct = (bias / mean_actual) * 100

print(f"\n📊 MODEL BIAS:")
print(f"  Mean Actual Price: ${mean_actual:.2f}")
print(f"  Mean Predicted Price: ${mean_pred:.2f}")
print(f"  Bias: ${bias:.2f} ({bias_pct:+.1f}%)")

if abs(bias_pct) < 5:
    print(f"  ✅ Model is well-calibrated (bias < 5%)")
elif abs(bias_pct) < 10:
    print(f"  ⚠️  Model has slight bias")
else:
    print(f"  ❌ Model has significant bias - consider recalibration")

# ============================================================================
# STEP 6: SAVE DETAILED ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("STEP 6: SAVING DETAILED ANALYSIS")
print("="*70)

analysis_path = f'{PREDICTION_FOLDER}/validation_analysis.csv'
val_analysis.to_csv(analysis_path, index=False)
print(f"\n✓ Saved detailed analysis: {analysis_path}")

summary = {
    'model': MODEL_NAME,
    'transformation': metrics.get('transformation', 'unknown'),
    'validation_metrics': metrics['validation'],
    'error_stats': {
        'mean_error': float(val_analysis['error'].mean()),
        'median_abs_error': float(val_analysis['abs_error'].median()),
        'mean_pct_error': float(val_analysis['pct_error'].mean()),
        'predictions_within_10pct': float((val_analysis['pct_error'] < 10).sum() / len(val_analysis) * 100),
        'predictions_within_20pct': float((val_analysis['pct_error'] < 20).sum() / len(val_analysis) * 100)
    },
    'bias': {
        'mean_actual': float(mean_actual),
        'mean_predicted': float(mean_pred),
        'bias_dollars': float(bias),
        'bias_percent': float(bias_pct)
    }
}

with open(f'{PREDICTION_FOLDER}/validation_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"✓ Saved summary: {PREDICTION_FOLDER}/validation_summary.json")

# ============================================================================
# STEP 7: VISUALIZATIONS
# ============================================================================

if PLOTTING_AVAILABLE:
    print("\n" + "="*70)
    print("STEP 7: CREATING VISUALIZATIONS")
    print("="*70)
    
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Actual vs Predicted
        ax1 = axes[0, 0]
        ax1.scatter(val_analysis['price'], val_analysis['predicted_price'], alpha=0.3, s=10)
        ax1.plot([val_analysis['price'].min(), val_analysis['price'].max()], 
                 [val_analysis['price'].min(), val_analysis['price'].max()], 
                 'r--', lw=2, label='Perfect prediction')
        ax1.set_xlabel('Actual Price ($)', fontsize=12)
        ax1.set_ylabel('Predicted Price ($)', fontsize=12)
        ax1.set_title(f'Actual vs Predicted ({MODEL_NAME.upper()} Model)', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Error Distribution
        ax2 = axes[0, 1]
        ax2.hist(val_analysis['error'], bins=50, edgecolor='black', alpha=0.7)
        ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero error')
        ax2.set_xlabel('Prediction Error ($)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Error Distribution', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Absolute Error
        ax3 = axes[1, 0]
        ax3.hist(val_analysis['abs_error'], bins=50, edgecolor='black', alpha=0.7, color='orange')
        ax3.set_xlabel('Absolute Error ($)', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title('Absolute Error Distribution', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Percentage Error
        ax4 = axes[1, 1]
        ax4.hist(val_analysis['pct_error'].clip(0, 100), bins=50, edgecolor='black', alpha=0.7, color='green')
        ax4.set_xlabel('Percentage Error (%)', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Percentage Error Distribution', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = f'{PREDICTION_FOLDER}/validation_plots.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Saved visualization: {plot_path}")
        
    except Exception as e:
        print(f"\n⚠️  Could not create plots: {e}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ QUANTILE MODEL VALIDATION COMPLETE!")
print("="*70)

print(f"""
📊 YOUR QUANTILE MODEL'S PERFORMANCE:
  Validation SMAPE: {smape:.2f}%
  MAE: ${metrics['validation']['mae']:.2f}
  R²: {metrics['validation']['r2']:.4f}
  
  {(val_analysis['pct_error'] < 20).sum() / len(val_analysis) * 100:.1f}% of predictions within 20% of actual price

📁 FILES CREATED:
  • {analysis_path}
  • {PREDICTION_FOLDER}/validation_summary.json
  • {PREDICTION_FOLDER}/validation_plots.png

🎯 READY FOR ENSEMBLE:
  Share these predictions with your lead for meta-learner training!
""")

print("\n" + "="*70)
print("Analysis complete! 📊")
print("="*70)
