"""
SBERT + CatBoost Inference Script (for Tuned Model)
=====================================================
Loads the tuned model and generates predictions on the test set.
"""

import pandas as pd
import numpy as np
import os
import json
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("SBERT + CATBOOST INFERENCE (TUNED MODEL)")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

# --- Point this to the folder of the tuned model ---
CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_tuned'
PREDICTION_FOLDER = 'predictions/sbert_catboost_tuned'
DATASET_FOLDER = 'dataset'

# ============================================================================
# STEP 1: LOAD MODEL AND METADATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINED MODEL AND METADATA")
print("="*70)

# Load the best model from the tuned training run
model_path = os.path.join(CHECKPOINT_FOLDER, 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"ERROR: Model not found at {model_path}")
    print(f"  Train the tuned model first!")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"Loaded model from: {model_path}")

# Load metadata to ensure consistency
with open(os.path.join(CHECKPOINT_FOLDER, 'sbert_info.json'), 'r') as f:
    sbert_info = json.load(f)

with open(os.path.join(CHECKPOINT_FOLDER, 'feature_info.json'), 'r') as f:
    feature_info = json.load(f)

print(f"Model expects {feature_info['total_features']} features.")

# ============================================================================
# STEP 2: LOAD AND PREPARE TEST DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 2: LOADING TEST DATA")
print("="*70)

# Use the filtered test data for consistency with training
test_complete_path = os.path.join(DATASET_FOLDER, 'test_complete_filtered.csv')

if not os.path.exists(test_complete_path):
    print(f"WARNING: Filtered test data not found at {test_complete_path}")
    test_complete_path = os.path.join(DATASET_FOLDER, 'test_complete.csv')
    print(f"  Falling back to original unfiltered test data.")

df_test = pd.read_csv(test_complete_path)
print(f"Loaded data source: {os.path.basename(test_complete_path)} with shape: {df_test.shape}")

# ============================================================================
# STEP 3: GENERATE TEXT EMBEDDINGS
# ============================================================================

print("\n" + "="*70)
print("STEP 3: GENERATING TEXT EMBEDDINGS")
print("="*70)

# Load the exact same SBERT model used in training
print(f"Loading SBERT model: {sbert_info['model_name']}...")
sbert_model = SentenceTransformer(sbert_info['model_name'])
print(f"SBERT model loaded")

# Generate embeddings
print(f"\nGenerating embeddings for test set...")
test_texts = df_test['catalog_content'].fillna('').tolist()
test_text_embeddings = sbert_model.encode(
    test_texts,
    show_progress_bar=True,
    batch_size=32
)
print(f"Test text embeddings shape: {test_text_embeddings.shape}")

# ============================================================================
# STEP 4: PREPARE FEATURE MATRIX
# ============================================================================

print("\n" + "="*70)
print("STEP 4: PREPARING FINAL FEATURE MATRIX")
print("="*70)

# Use the exact same structural features from training
structural_features = feature_info['structural_features']
print(f"Extracting {len(structural_features)} structural features...")

# Verify all required features exist in the test data
missing_features = [f for f in structural_features if f not in df_test.columns]
if missing_features:
    print(f"ERROR: Missing required features in test data: {missing_features}")
    exit(1)

test_structural = df_test[structural_features].values
print(f"Test structural features shape: {test_structural.shape}")

# Combine text embeddings and structural features
X_test = np.concatenate([test_text_embeddings, test_structural], axis=1)
print(f"\nFinal test feature matrix shape: {X_test.shape}")

# Final check to ensure feature count matches the trained model
if X_test.shape[1] != feature_info['total_features']:
    print(f"ERROR: Feature count mismatch!")
    print(f"  Model expects: {feature_info['total_features']}")
    print(f"  Generated:     {X_test.shape[1]}")
    exit(1)

print(f"Feature count matches training: {X_test.shape[1]} features.")

# ============================================================================
# STEP 5: GENERATE AND SAVE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: GENERATING AND SAVING PREDICTIONS")
print("="*70)

print(f"Predicting on {len(df_test):,} test samples...")

# Predict in log space
test_pred_log = model.predict(X_test)

# Inverse transform to get actual price predictions
test_pred = np.expm1(test_pred_log)

# Post-processing: ensure no negative prices
test_pred = np.maximum(test_pred, 0.01)
print(f"Predictions generated and inverse-transformed.")

# Create submission dataframe
submission_df = pd.DataFrame({
    'sample_id': df_test['sample_id'],
    'price': test_pred
})

# Save in competition submission format
submission_path = os.path.join(PREDICTION_FOLDER, 'test_out_tuned.csv')
submission_df.to_csv(submission_path, index=False)
print(f"\nSubmission file saved to: {submission_path}")

# Show sample predictions
print(f"\n--- SAMPLE PREDICTIONS ---")
print(submission_df.head(10).to_string(index=False))
print("--------------------------")

print("\n" + "="*70)
print("✅ TUNED MODEL INFERENCE COMPLETE!")
print("="*70)