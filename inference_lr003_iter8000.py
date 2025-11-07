"""
Inference Script for Experiment: LR=0.03, Iter=8000
====================================================
Generates test predictions using the trained model
"""

import pandas as pd
import numpy as np
import os
import json
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("INFERENCE: LR=0.03, ITERATIONS=8000 MODEL")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CHECKPOINT_FOLDER = 'checkpoints/sbert_catboost_exp_lr003_iter8000'
PREDICTION_FOLDER = 'predictions/sbert_catboost_exp_lr003_iter8000'
DATASET_FOLDER = 'dataset'

# ============================================================================
# STEP 1: LOAD MODEL AND METADATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING MODEL")
print("="*70)

model_path = os.path.join(CHECKPOINT_FOLDER, 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"❌ ERROR: Model not found at {model_path}")
    print(f"   Train the model first!")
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
if not os.path.exists(test_complete_path):
    print(f"❌ ERROR: {test_complete_path} not found!")
    exit(1)

df_test = pd.read_csv(test_complete_path)
print(f"✓ Loaded test data: {df_test.shape}")

# ============================================================================
# STEP 3: GENERATE FEATURES
# ============================================================================

print("\n" + "="*70)
print("STEP 3: GENERATING FEATURES")
print("="*70)

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

# Check for cached test embeddings
test_emb_path = os.path.join(CHECKPOINT_FOLDER, 'test_text_embeddings.npy')
main_test_emb = 'checkpoints/sbert_catboost_finetuned/test_text_embeddings.npy'

if os.path.exists(test_emb_path):
    test_text_embeddings = np.load(test_emb_path)
    print("✓ Loaded cached test embeddings from experiment folder")
elif os.path.exists(main_test_emb):
    test_text_embeddings = np.load(main_test_emb)
    np.save(test_emb_path, test_text_embeddings)
    print("✓ Loaded test embeddings from finetuned folder and cached")
else:
    print("Generating test embeddings...")
    test_texts = df_test['catalog_content'].fillna('').tolist()
    test_text_embeddings = sbert_model.encode(test_texts, show_progress_bar=True, batch_size=32)
    np.save(test_emb_path, test_text_embeddings)
    print("✓ Test embeddings generated and cached")

# Structural features
structural_features = feature_info['structural_features']
test_structural = df_test[structural_features].values

# Combine
X_test = np.concatenate([test_text_embeddings, test_structural], axis=1)
print(f"✓ Final test feature matrix: {X_test.shape}")

# ============================================================================
# STEP 4: GENERATE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 4: GENERATING PREDICTIONS")
print("="*70)

print(f"Predicting on {len(df_test):,} test samples...")

test_pred_log = model.predict(X_test)
test_pred = np.expm1(test_pred_log)
test_pred = np.maximum(test_pred, 0.01)

print(f"✓ Predictions generated")
print(f"  Range: ${test_pred.min():.2f} - ${test_pred.max():.2f}")
print(f"  Mean: ${test_pred.mean():.2f}")
print(f"  Median: ${np.median(test_pred):.2f}")

# ============================================================================
# STEP 5: SAVE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: SAVING PREDICTIONS")
print("="*70)

submission_df = pd.DataFrame({
    'sample_id': df_test['sample_id'],
    'price': test_pred
})

# Save for meta-learner
test_pred_path = os.path.join(PREDICTION_FOLDER, 'test_predictions.csv')
submission_df.to_csv(test_pred_path, index=False)
print(f"✓ Saved for meta-learner: {test_pred_path}")

# Save for competition submission
submission_path = os.path.join(PREDICTION_FOLDER, 'test_out_lr003_iter8000.csv')
submission_df.to_csv(submission_path, index=False)
print(f"✓ Saved for competition: {submission_path}")

print(f"\n📊 Sample predictions (first 10):")
print(submission_df.head(10).to_string(index=False))

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ INFERENCE COMPLETE!")
print("="*70)

print(f"""
📁 FILES CREATED:
  • {test_pred_path} (for ensemble)
  • {submission_path} (for competition)

📊 PREDICTIONS:
  Total: {len(submission_df):,}
  Range: ${test_pred.min():.2f} - ${test_pred.max():.2f}
  Mean: ${test_pred.mean():.2f}

🎯 READY FOR SUBMISSION!
  If validation SMAPE improved, use this test_out file.
""")

print("\n" + "="*70)
print("Test predictions ready! 🚀")
print("="*70)
