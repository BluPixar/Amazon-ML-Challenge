"""
Test Best Model on Last 10K Rows (Holdout Set)
===============================================
Tests a specified trained model on the last 10,000 rows of 
train_complete_filtered.csv, which act as a true holdout test set.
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
# CONFIGURATION - SET THE PATH TO THE MODEL YOU WANT TO TEST
# ============================================================================

# --- CHANGE THIS LINE TO TEST DIFFERENT MODELS ---
BEST_MODEL_CHECKPOINT = 'checkpoints/sbert_catboost_backup_20251012_184718'
DATASET_FOLDER = 'dataset'

# --- The rest of the script is now automatic ---
MODEL_TAG = Path(BEST_MODEL_CHECKPOINT).name # e.g., 'sbert_catboost_backup_20251012_184718'

print(f"\nEvaluating model: {MODEL_TAG}")
print(f"Model path: {BEST_MODEL_CHECKPOINT}")

# ============================================================================
# STEP 1: LOAD TRAINED MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINED MODEL")
print("="*70)

model_path = os.path.join(BEST_MODEL_CHECKPOINT, 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"ERROR: Model not found at {model_path}")
    print(f"Please check the BEST_MODEL_CHECKPOINT path.")
    exit(1)

# Check for the feature info file, which is crucial
feature_info_path = os.path.join(BEST_MODEL_CHECKPOINT, 'feature_info.json')
if not os.path.exists(feature_info_path):
    print(f"ERROR: feature_info.json not found in {BEST_MODEL_CHECKPOINT}")
    print(f"This file is required to know which features the model was trained on.")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"Loaded model: {model_path}")

with open(feature_info_path, 'r') as f:
    feature_info = json.load(f)
print(f"Loaded feature info")

# ============================================================================
# STEP 2: LOAD HOLDOUT DATA (LAST 10K ROWS)
# ============================================================================

print("\n" + "="*70)
print("STEP 2: LOADING HOLDOUT DATA")
print("="*70)

train_filtered_path = os.path.join(DATASET_FOLDER, 'train_complete_filtered.csv')
df_full = pd.read_csv(train_filtered_path)
df_holdout = df_full.iloc[-10000:].copy()
print(f"Extracted holdout set: {df_holdout.shape}")

# ============================================================================
# STEP 3 & 4: GENERATE FEATURES
# ============================================================================

print("\n" + "="*70)
print("STEP 3 & 4: GENERATING FEATURES")
print("="*70)

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
holdout_emb_path = os.path.join(BEST_MODEL_CHECKPOINT, 'holdout_text_embeddings.npy')

if os.path.exists(holdout_emb_path):
    print("Loading cached holdout embeddings...")
    holdout_text_embeddings = np.load(holdout_emb_path)
else:
    print("Generating embeddings for holdout set...")
    holdout_texts = df_holdout['catalog_content'].fillna('').tolist()
    holdout_text_embeddings = sbert_model.encode(holdout_texts, show_progress_bar=True, batch_size=32)
    np.save(holdout_emb_path, holdout_text_embeddings)
    print("Embeddings generated and cached.")

structural_features = feature_info['structural_features']
holdout_structural = df_holdout[structural_features].values
X_holdout = np.concatenate([holdout_text_embeddings, holdout_structural], axis=1)
print(f"Final feature matrix created: {X_holdout.shape}")

# ============================================================================
# STEP 5 & 6: PREDICT AND EVALUATE
# ============================================================================

print("\n" + "="*70)
print("STEP 5 & 6: PREDICTING AND EVALUATING")
print("="*70)

print(f"Predicting on {len(df_holdout):,} holdout samples...")
holdout_pred_log = model.predict(X_holdout)
holdout_pred = np.maximum(np.expm1(holdout_pred_log), 0.01)
holdout_actual = df_holdout['price'].values

def calculate_smape(actual, predicted):
    return 100 * np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted)))

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mae = mean_absolute_error(holdout_actual, holdout_pred)
rmse = np.sqrt(mean_squared_error(holdout_actual, holdout_pred))
smape = calculate_smape(holdout_actual, holdout_pred)
r2 = r2_score(holdout_actual, holdout_pred)

print("\nHOLDOUT SET PERFORMANCE (COMPLETELY UNSEEN DATA):")
print(f"  MAE:     ${mae:.2f}")
print(f"  RMSE:    ${rmse:.2f}")
print(f"  SMAPE:   {smape:.2f}%")
print(f"  R-squared: {r2:.4f}")

# ============================================================================
# STEP 7, 8, & 9: ANALYSIS AND SAVING
# ============================================================================

print("\n" + "="*70)
print("STEP 7, 8, & 9: ANALYSIS AND SAVING")
print("="*70)

holdout_analysis = pd.DataFrame({
    'sample_id': df_holdout['sample_id'].values,
    'actual_price': holdout_actual,
    'predicted_price': holdout_pred,
    'error': holdout_pred - holdout_actual
})

output_folder = 'holdout_evaluation'
Path(output_folder).mkdir(exist_ok=True)

# Use the dynamic MODEL_TAG for unique filenames
analysis_path = os.path.join(output_folder, f'holdout_predictions_{MODEL_TAG}.csv')
holdout_analysis.to_csv(analysis_path, index=False)
print(f"Saved detailed predictions: {analysis_path}")

summary = {
    'model': MODEL_TAG,
    'metrics': {'mae': float(mae), 'rmse': float(rmse), 'smape': float(smape), 'r2': float(r2)}
}

summary_path = os.path.join(output_folder, f'holdout_summary_{MODEL_TAG}.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"Saved summary: {summary_path}")

print("\n" + "="*70)
print("HOLDOUT EVALUATION COMPLETE")
print("="*70)