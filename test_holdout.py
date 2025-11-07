"""
Test Best Model on Last 10K Rows (Holdout Set)
===============================================
Tests the best trained model on the last 10,000 rows of train_complete_filtered.csv
These rows were never seen during training - acts as a true holdout test set
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("HOLDOUT SET EVALUATION (LAST 10K ROWS)")
print("="*70)

# ============================================================================
# CONFIGURATION - YOUR BEST MODEL
# ============================================================================

# Your best model: LR=0.03, Iterations=8000
BEST_MODEL_CHECKPOINT = 'checkpoints/sbert_catboost_exp_lr003_iter8000'
DATASET_FOLDER = 'dataset'

print(f"\nEvaluating best model: lr003_iter8000")
print(f"Model path: {BEST_MODEL_CHECKPOINT}")
print(f"Validation SMAPE: ~50.56-50.65%")

# ============================================================================
# STEP 1: LOAD TRAINED MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINED MODEL")
print("="*70)

model_path = os.path.join(BEST_MODEL_CHECKPOINT, 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"ERROR: Model not found at {model_path}")
    print(f"Make sure you've trained the lr003_iter8000 model first")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"Loaded model: {model_path}")

# Load feature info
with open(os.path.join(BEST_MODEL_CHECKPOINT, 'feature_info.json'), 'r') as f:
    feature_info = json.load(f)
print(f"Loaded feature info")

# ============================================================================
# STEP 2: LOAD HOLDOUT DATA (LAST 10K ROWS)
# ============================================================================

print("\n" + "="*70)
print("STEP 2: LOADING HOLDOUT DATA")
print("="*70)

train_filtered_path = os.path.join(DATASET_FOLDER, 'train_complete_filtered.csv')
if not os.path.exists(train_filtered_path):
    print(f"ERROR: {train_filtered_path} not found")
    exit(1)

df_full = pd.read_csv(train_filtered_path)
print(f"Loaded full filtered dataset: {df_full.shape}")

# Get last 10,000 rows (holdout set)
df_holdout = df_full.iloc[-10000:].copy()
print(f"Extracted holdout set: {df_holdout.shape}")
print(f"Holdout price range: ${df_holdout['price'].min():.2f} - ${df_holdout['price'].max():.2f}")

# ============================================================================
# STEP 3: GENERATE TEXT EMBEDDINGS FOR HOLDOUT SET
# ============================================================================

print("\n" + "="*70)
print("STEP 3: GENERATING TEXT EMBEDDINGS")
print("="*70)

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

# Check if embeddings cached
holdout_emb_path = os.path.join(BEST_MODEL_CHECKPOINT, 'holdout_text_embeddings.npy')

if os.path.exists(holdout_emb_path):
    print("Loading cached holdout embeddings...")
    holdout_text_embeddings = np.load(holdout_emb_path)
    print(f"Loaded cached embeddings: {holdout_text_embeddings.shape}")
else:
    print("Generating embeddings for holdout set...")
    holdout_texts = df_holdout['catalog_content'].fillna('').tolist()
    holdout_text_embeddings = sbert_model.encode(
        holdout_texts,
        show_progress_bar=True,
        batch_size=32
    )
    # Cache for future runs
    np.save(holdout_emb_path, holdout_text_embeddings)
    print(f"Embeddings generated and cached: {holdout_text_embeddings.shape}")

# ============================================================================
# STEP 4: PREPARE FEATURE MATRIX
# ============================================================================

print("\n" + "="*70)
print("STEP 4: PREPARING FEATURES")
print("="*70)

structural_features = feature_info['structural_features']
print(f"Using {len(structural_features)} structural features")

holdout_structural = df_holdout[structural_features].values

# Combine text embeddings + structural features
X_holdout = np.concatenate([holdout_text_embeddings, holdout_structural], axis=1)

print(f"Final feature matrix: {X_holdout.shape}")

# ============================================================================
# STEP 5: GENERATE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: GENERATING PREDICTIONS")
print("="*70)

print(f"Predicting on {len(df_holdout):,} holdout samples...")

# Predict in log space
holdout_pred_log = model.predict(X_holdout)

# Convert back to original price scale
holdout_pred = np.expm1(holdout_pred_log)

# Ensure positive predictions
holdout_pred = np.maximum(holdout_pred, 0.01)

print(f"Predictions generated")
print(f"Predicted price range: ${holdout_pred.min():.2f} - ${holdout_pred.max():.2f}")
print(f"Predicted price mean: ${holdout_pred.mean():.2f}")

# ============================================================================
# STEP 6: CALCULATE SMAPE AND OTHER METRICS
# ============================================================================

print("\n" + "="*70)
print("STEP 6: CALCULATING METRICS")
print("="*70)

holdout_actual = df_holdout['price'].values

def calculate_smape(actual, predicted):
    """Calculate SMAPE (Symmetric Mean Absolute Percentage Error)"""
    return 100 * np.mean(np.abs(predicted - actual) / ((np.abs(actual) + np.abs(predicted)) / 2))

# Calculate metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(holdout_actual, holdout_pred)
rmse = np.sqrt(mean_squared_error(holdout_actual, holdout_pred))
smape = calculate_smape(holdout_actual, holdout_pred)
r2 = r2_score(holdout_actual, holdout_pred)

print("\nHOLDOUT SET PERFORMANCE (COMPLETELY UNSEEN DATA):")
print(f"  MAE (Mean Absolute Error):  ${mae:.2f}")
print(f"  RMSE (Root Mean Squared Error): ${rmse:.2f}")
print(f"  SMAPE: {smape:.2f}%")
print(f"  R-squared: {r2:.4f}")

# ============================================================================
# STEP 7: DETAILED ERROR ANALYSIS
# ============================================================================

print("\n" + "="*70)
print("STEP 7: ERROR ANALYSIS")
print("="*70)

# Create analysis dataframe
holdout_analysis = pd.DataFrame({
    'sample_id': df_holdout['sample_id'].values,
    'actual_price': holdout_actual,
    'predicted_price': holdout_pred,
    'error': holdout_pred - holdout_actual,
    'abs_error': np.abs(holdout_pred - holdout_actual),
    'pct_error': (np.abs(holdout_pred - holdout_actual) / holdout_actual) * 100
})

print("\nERROR STATISTICS:")
print(f"  Mean Error: ${holdout_analysis['error'].mean():.2f}")
print(f"  Median Absolute Error: ${holdout_analysis['abs_error'].median():.2f}")
print(f"  90th Percentile Error: ${holdout_analysis['abs_error'].quantile(0.9):.2f}")
print(f"  Max Error: ${holdout_analysis['abs_error'].max():.2f}")

print("\nPERCENTAGE ERROR DISTRIBUTION:")
print(f"  Mean: {holdout_analysis['pct_error'].mean():.2f}%")
print(f"  Median: {holdout_analysis['pct_error'].median():.2f}%")
print(f"  Predictions within 10%: {(holdout_analysis['pct_error'] < 10).sum() / len(holdout_analysis) * 100:.1f}%")
print(f"  Predictions within 20%: {(holdout_analysis['pct_error'] < 20).sum() / len(holdout_analysis) * 100:.1f}%")
print(f"  Predictions within 50%: {(holdout_analysis['pct_error'] < 50).sum() / len(holdout_analysis) * 100:.1f}%")

# Model bias check
mean_actual = holdout_actual.mean()
mean_pred = holdout_pred.mean()
bias = mean_pred - mean_actual
bias_pct = (bias / mean_actual) * 100

print("\nMODEL BIAS:")
print(f"  Mean Actual Price: ${mean_actual:.2f}")
print(f"  Mean Predicted Price: ${mean_pred:.2f}")
print(f"  Bias: ${bias:.2f} ({bias_pct:+.1f}%)")

if abs(bias_pct) < 5:
    print(f"  Model is well-calibrated")
elif abs(bias_pct) < 10:
    print(f"  Model has slight bias")
else:
    print(f"  Model has significant bias")

# ============================================================================
# STEP 8: SHOW BEST AND WORST PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 8: BEST & WORST PREDICTIONS")
print("="*70)

best_5 = holdout_analysis.nsmallest(5, 'abs_error')
print("\nTOP 5 BEST PREDICTIONS:")
for idx, row in best_5.iterrows():
    print(f"\n  Sample ID: {row['sample_id']}")
    print(f"    Actual: ${row['actual_price']:.2f}")
    print(f"    Predicted: ${row['predicted_price']:.2f}")
    print(f"    Error: ${row['error']:.2f}")

worst_5 = holdout_analysis.nlargest(5, 'abs_error')
print("\nTOP 5 WORST PREDICTIONS:")
for idx, row in worst_5.iterrows():
    print(f"\n  Sample ID: {row['sample_id']}")
    print(f"    Actual: ${row['actual_price']:.2f}")
    print(f"    Predicted: ${row['predicted_price']:.2f}")
    print(f"    Error: ${row['error']:.2f} ({row['pct_error']:.1f}%)")

# ============================================================================
# STEP 9: SAVE RESULTS
# ============================================================================

print("\n" + "="*70)
print("STEP 9: SAVING RESULTS")
print("="*70)

# Save detailed analysis
output_folder = 'holdout_evaluation'
Path(output_folder).mkdir(exist_ok=True)

analysis_path = os.path.join(output_folder, 'holdout_predictions_lr003_iter8000.csv')
holdout_analysis.to_csv(analysis_path, index=False)
print(f"Saved detailed predictions: {analysis_path}")

# Save summary metrics
summary = {
    'model': 'lr003_iter8000',
    'model_checkpoint': BEST_MODEL_CHECKPOINT,
    'validation_smape': '50.56-50.65%',
    'holdout_size': len(df_holdout),
    'metrics': {
        'mae': float(mae),
        'rmse': float(rmse),
        'smape': float(smape),
        'r2': float(r2)
    },
    'error_stats': {
        'mean_error': float(holdout_analysis['error'].mean()),
        'median_abs_error': float(holdout_analysis['abs_error'].median()),
        'mean_pct_error': float(holdout_analysis['pct_error'].mean()),
        'predictions_within_10pct': float((holdout_analysis['pct_error'] < 10).sum() / len(holdout_analysis) * 100),
        'predictions_within_20pct': float((holdout_analysis['pct_error'] < 20).sum() / len(holdout_analysis) * 100)
    },
    'bias': {
        'mean_actual': float(mean_actual),
        'mean_predicted': float(mean_pred),
        'bias_dollars': float(bias),
        'bias_percent': float(bias_pct)
    }
}

summary_path = os.path.join(output_folder, 'holdout_summary_lr003_iter8000.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"Saved summary: {summary_path}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("HOLDOUT EVALUATION COMPLETE")
print("="*70)

print(f"""
MODEL: lr003_iter8000 (learning_rate=0.03, iterations=8000)
VALIDATION SMAPE: ~50.56-50.65%

HOLDOUT SET PERFORMANCE (COMPLETELY UNSEEN DATA):
  SMAPE: {smape:.2f}%
  MAE: ${mae:.2f}
  R-squared: {r2:.4f}
  
  {(holdout_analysis['pct_error'] < 20).sum() / len(holdout_analysis) * 100:.1f}% of predictions within 20% of actual price

FILES SAVED:
  - {analysis_path}
  - {summary_path}

The holdout SMAPE is a more realistic estimate of test set performance
since these 10,000 rows were never used during training or validation.
""")

print("\n" + "="*70)
print("Evaluation complete")
print("="*70)