"""
Inference Script for Experiment: LR=0.01, Iter=8000
====================================================
Generates test predictions using the trained model from the
'lr001_iter8000' experiment.
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("INFERENCE SCRIPT FOR LR=0.01 EXPERIMENT")
print("="*70)

# ============================================================================
# CONFIGURATION - Point to the correct experiment folders
# ============================================================================

CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_exp_lr001_iter8000'
PREDICTION_FOLDER = 'predictions/sbert_catboost_exp_lr001_iter8000'
DATASET_FOLDER = 'dataset'

# Ensure the prediction folder exists
Path(PREDICTION_FOLDER).mkdir(parents=True, exist_ok=True)


# ============================================================================
# STEP 1: LOAD MODEL AND METADATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINED MODEL")
print("="*70)

model_path = os.path.join(CHECKPOINT_FOLDER, 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"❌ ERROR: Model not found at {model_path}")
    print(f"   Train the 'lr001_iter8000' model first!")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"✓ Loaded model: {model_path}")

with open(os.path.join(CHECKPOINT_FOLDER, 'feature_info.json'), 'r') as f:
    feature_info = json.load(f)
print(f"✓ Loaded feature info")

# ============================================================================
# STEP 2: LOAD TEST DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 2: LOADING TEST DATA")
print("="*70)

test_complete_path = os.path.join(DATASET_FOLDER, 'test_complete.csv')
df_test = pd.read_csv(test_complete_path)
print(f"✓ Loaded test data: {df_test.shape}")

# ============================================================================
# STEP 3: GENERATE FEATURES FOR TEST SET
# ============================================================================

print("\n" + "="*70)
print("STEP 3: GENERATING FEATURES")
print("="*70)

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

print("Generating test embeddings...")
test_texts = df_test['catalog_content'].fillna('').tolist()
test_text_embeddings = sbert_model.encode(test_texts, show_progress_bar=True, batch_size=32)

# Structural features
structural_features = feature_info['structural_features']
test_structural = df_test[structural_features].values

# Combine
X_test = np.concatenate([test_text_embeddings, test_structural], axis=1)
print(f"\n✓ Final test feature matrix created: {X_test.shape}")

# ============================================================================
# STEP 4: GENERATE AND SAVE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 4: GENERATING & SAVING PREDICTIONS")
print("="*70)

print(f"Predicting on {len(df_test):,} test samples...")

test_pred_log = model.predict(X_test)
test_pred = np.maximum(np.expm1(test_pred_log), 0.01)

print(f"✓ Predictions generated.")

# Create the submission dataframe
submission_df = pd.DataFrame({
    'sample_id': df_test['sample_id'],
    'price': test_pred
})

# Save the submission file with a unique name for this experiment
submission_path = os.path.join(PREDICTION_FOLDER, 'test_out_lr001_iter8000.csv')
submission_df.to_csv(submission_path, index=False)
print(f"\n✓ Submission file saved to: {submission_path}")

print(f"\n--- Sample Predictions ---")
print(submission_df.head(10).to_string(index=False))

print("\n" + "="*70)
print("✅ INFERENCE COMPLETE!")
print("="*70)