"""
SBERT + CatBoost Inference (Quantile Model)
============================================
Generate predictions on test.csv using Quantile-trained model
"""

import pandas as pd
import numpy as np
import os
import json
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("INFERENCE WITH QUANTILE MODEL")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    'checkpoint_folder': 'checkpoints/sbert_catboost_quantile',
    'prediction_folder': 'predictions/sbert_catboost_quantile'
}

# ============================================================================
# STEP 1: LOAD MODEL AND TRANSFORMER
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINED MODEL & QUANTILE TRANSFORMER")
print("="*70)

# Load model
model_path = os.path.join(CONFIG['checkpoint_folder'], 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"❌ ERROR: Model not found at {model_path}")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"✓ Loaded model from: {model_path}")

# Load Quantile Transformer
transformer_path = os.path.join(CONFIG['checkpoint_folder'], 'quantile_transformer.pkl')
if not os.path.exists(transformer_path):
    print(f"❌ ERROR: Quantile transformer not found!")
    exit(1)

with open(transformer_path, 'rb') as f:
    quantile_transformer = pickle.load(f)
print(f"✓ Loaded Quantile Transformer")

# Load metadata
with open(os.path.join(CONFIG['checkpoint_folder'], 'sbert_info.json'), 'r') as f:
    sbert_info = json.load(f)

with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'r') as f:
    feature_info = json.load(f)

print(f"✓ Model expects {feature_info['total_features']} features")

# ============================================================================
# STEP 2: LOAD TEST DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 2: LOADING TEST DATA")
print("="*70)

test_complete_path = os.path.join(CONFIG['dataset_folder'], 'test_complete.csv')

if not os.path.exists(test_complete_path):
    print(f"❌ ERROR: {test_complete_path} not found!")
    exit(1)

df_test = pd.read_csv(test_complete_path)
print(f"✓ Loaded test_complete.csv: {df_test.shape}")

# ============================================================================
# STEP 3: GENERATE TEXT EMBEDDINGS
# ============================================================================

print("\n" + "="*70)
print("STEP 3: GENERATING TEXT EMBEDDINGS")
print("="*70)

print(f"Loading SBERT model: {sbert_info['model_name']}...")
sbert_model = SentenceTransformer(sbert_info['model_name'])
print(f"✓ SBERT model loaded")

test_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'test_text_embeddings.npy')

# Try to load from main folder
main_test_emb = 'checkpoints/sbert_catboost/test_text_embeddings.npy'

if os.path.exists(test_embeddings_path):
    print(f"\n✓ Loading cached test embeddings from quantile folder...")
    test_text_embeddings = np.load(test_embeddings_path)
elif os.path.exists(main_test_emb):
    print(f"\n✓ Loading cached test embeddings from main folder...")
    test_text_embeddings = np.load(main_test_emb)
    np.save(test_embeddings_path, test_text_embeddings)
else:
    print(f"\nGenerating embeddings for test set...")
    test_texts = df_test['catalog_content'].fillna('').tolist()
    test_text_embeddings = sbert_model.encode(
        test_texts,
        show_progress_bar=True,
        batch_size=32
    )
    np.save(test_embeddings_path, test_text_embeddings)

print(f"✓ Test text embeddings: {test_text_embeddings.shape}")

# ============================================================================
# STEP 4: PREPARE FEATURE MATRIX
# ============================================================================

print("\n" + "="*70)
print("STEP 4: PREPARING FEATURE MATRIX")
print("="*70)

structural_features = feature_info['structural_features']
test_structural = df_test[structural_features].values
X_test = np.concatenate([test_text_embeddings, test_structural], axis=1)

print(f"✓ Final test feature matrix: {X_test.shape}")

# ============================================================================
# STEP 5: GENERATE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: GENERATING PREDICTIONS WITH QUANTILE INVERSE TRANSFORM")
print("="*70)

print(f"\nPredicting on {len(df_test):,} test samples...")

# Predict in transformed space
test_pred_transformed = model.predict(X_test)

# CRITICAL: Inverse transform back to original price scale!
test_pred = quantile_transformer.inverse_transform(
    test_pred_transformed.reshape(-1, 1)
).ravel()

# Ensure positive predictions
test_pred = np.maximum(test_pred, 0.01)

print(f"✓ Predictions generated and inverse-transformed")
print(f"  Range: ${test_pred.min():.2f} - ${test_pred.max():.2f}")
print(f"  Mean: ${test_pred.mean():.2f}")
print(f"  Median: ${np.median(test_pred):.2f}")

# ============================================================================
# STEP 6: SAVE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 6: SAVING PREDICTIONS")
print("="*70)

test_predictions = pd.DataFrame({
    'sample_id': df_test['sample_id'].values,
    'predicted_price': test_pred
})

test_pred_path = os.path.join(CONFIG['prediction_folder'], 'test_predictions.csv')
test_predictions.to_csv(test_pred_path, index=False)
print(f"\n✓ Saved predictions for meta-learner: {test_pred_path}")

submission_path = os.path.join(CONFIG['prediction_folder'], 'test_out.csv')
test_predictions.to_csv(submission_path, index=False)
print(f"✓ Saved competition submission: {submission_path}")

print(f"\n📊 SAMPLE PREDICTIONS (first 10 rows):")
print(test_predictions.head(10).to_string(index=False))

print("\n" + "="*70)
print("✅ INFERENCE COMPLETE WITH QUANTILE MODEL!")
print("="*70)

print(f"""
📁 FILES CREATED:
  • {test_pred_path} (75,000 rows)
  • {submission_path} (75,000 rows)

🎯 QUANTILE MODEL ADVANTAGE:
  Better handling of extreme values ($500-$900 items)
  More balanced predictions across all price ranges
  
Ready for ensemble integration! 🚀
""")
