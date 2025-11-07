"""
SBERT + CatBoost Inference Script (for Fine-Tuned Model)
=========================================================
Loads the fine-tuned model and generates predictions on the test set.
"""

import pandas as pd
import numpy as np
import os
import json
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("SBERT + CATBOOST INFERENCE (FINE-TUNED MODEL)")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

# --- Point this to the folders of the fine-tuned model ---
CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_finetuned'
PREDICTION_FOLDER = 'predictions/sbert_catboost_finetuned'
DATASET_FOLDER = 'dataset'

# ============================================================================
# STEP 1: LOAD MODEL AND METADATA
# ============================================================================

print("\nLoading trained model and metadata...")
model_path = os.path.join(CHECKPOINT_FOLDER, 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"ERROR: Model not found at {model_path}. Train the fine-tuned model first!")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"Loaded model from: {model_path}")

with open(os.path.join(CHECKPOINT_FOLDER, 'feature_info.json'), 'r') as f:
    feature_info = json.load(f)

# ============================================================================
# STEP 2: LOAD AND PREPARE TEST DATA
# ============================================================================

print("\nLoading and preparing test data...")
test_complete_path = os.path.join(DATASET_FOLDER, 'test_complete.csv')
df_test = pd.read_csv(test_complete_path)
print(f"Loaded test data with shape: {df_test.shape}")

# ============================================================================
# STEP 3: GENERATE FEATURES
# ============================================================================

print("\nGenerating features for the test set...")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
test_texts = df_test['catalog_content'].fillna('').tolist()
test_text_embeddings = sbert_model.encode(test_texts, show_progress_bar=True, batch_size=32)

structural_features = feature_info['structural_features']
test_structural = df_test[structural_features].values
X_test = np.concatenate([test_text_embeddings, test_structural], axis=1)
print(f"Final test feature matrix shape: {X_test.shape}")

# ============================================================================
# STEP 4: GENERATE AND SAVE PREDICTIONS
# ============================================================================

print("\nGenerating and saving predictions...")
test_pred_log = model.predict(X_test)
test_pred = np.expm1(test_pred_log)
test_pred = np.maximum(test_pred, 0.01)

submission_df = pd.DataFrame({'sample_id': df_test['sample_id'], 'price': test_pred})

# --- New output filename to prevent overwriting ---
submission_path = os.path.join(PREDICTION_FOLDER, 'test_out_finetuned.csv')
submission_df.to_csv(submission_path, index=False)
print(f"\nSubmission file saved to: {submission_path}")

print("\n" + "="*70)
print("✅ FINE-TUNED MODEL INFERENCE COMPLETE!")
print("="*70)