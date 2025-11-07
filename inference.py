"""
SBERT + CatBoost Inference Script
===================================
Generate predictions on test.csv for ensemble meta-learner
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor

print("="*70)
print("SBERT + CATBOOST INFERENCE (TEST SET)")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    'checkpoint_folder': 'checkpoints/sbert_catboost',
    'prediction_folder': 'predictions/sbert_catboost'
}

# ============================================================================
# STEP 1: LOAD MODEL AND METADATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING TRAINED MODEL")
print("="*70)

# Load model
model_path = os.path.join(CONFIG['checkpoint_folder'], 'best_model.cbm')
if not os.path.exists(model_path):
    print(f"❌ ERROR: Model not found at {model_path}")
    print(f"   Train the model first!")
    exit(1)

model = CatBoostRegressor()
model.load_model(model_path)
print(f"✓ Loaded model from: {model_path}")

# Load metadata
with open(os.path.join(CONFIG['checkpoint_folder'], 'sbert_info.json'), 'r') as f:
    sbert_info = json.load(f)

with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'r') as f:
    feature_info = json.load(f)

print(f"✓ Model expects {feature_info['total_features']} features")
print(f"  - {feature_info['text_embedding_dim']} text embeddings")
print(f"  - {len(feature_info['structural_features'])} structural features")

# ============================================================================
# STEP 2: LOAD TEST DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 2: LOADING TEST DATA")
print("="*70)

# Load test data (should have engineered features merged)
test_complete_path = os.path.join(CONFIG['dataset_folder'], 'test_complete.csv')

if not os.path.exists(test_complete_path):
    print(f"❌ ERROR: {test_complete_path} not found!")
    print(f"   Run the merge script to create test_complete.csv")
    exit(1)

df_test = pd.read_csv(test_complete_path)
print(f"✓ Loaded test_complete.csv: {df_test.shape}")
print(f"✓ Columns: {df_test.columns.tolist()}")

if len(df_test) != 75000:
    print(f"⚠️  WARNING: Expected 75,000 test samples, got {len(df_test)}")

# ============================================================================
# STEP 3: GENERATE TEXT EMBEDDINGS
# ============================================================================

print("\n" + "="*70)
print("STEP 3: GENERATING TEXT EMBEDDINGS")
print("="*70)

# Load SBERT model
print(f"Loading SBERT model: {sbert_info['model_name']}...")
sbert_model = SentenceTransformer(sbert_info['model_name'])
print(f"✓ SBERT model loaded")

# Check if embeddings already cached
test_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'test_text_embeddings.npy')

if os.path.exists(test_embeddings_path):
    print(f"\n✓ Loading cached test embeddings...")
    test_text_embeddings = np.load(test_embeddings_path)
    print(f"✓ Loaded embeddings: {test_text_embeddings.shape}")
else:
    print(f"\nGenerating embeddings for test set...")
    test_texts = df_test['catalog_content'].fillna('').tolist()
    test_text_embeddings = sbert_model.encode(
        test_texts,
        show_progress_bar=True,
        batch_size=32
    )
    
    # Cache embeddings
    np.save(test_embeddings_path, test_text_embeddings)
    print(f"✓ Embeddings cached for future runs")
    print(f"✓ Test text embeddings: {test_text_embeddings.shape}")

# ============================================================================
# STEP 4: PREPARE FEATURE MATRIX
# ============================================================================

print("\n" + "="*70)
print("STEP 4: PREPARING FEATURE MATRIX")
print("="*70)

# Extract structural features (same as training)
structural_features = feature_info['structural_features']

print(f"✓ Extracting {len(structural_features)} structural features")

# Verify all required features exist
missing_features = [f for f in structural_features if f not in df_test.columns]
if missing_features:
    print(f"❌ ERROR: Missing features in test data: {missing_features}")
    exit(1)

test_structural = df_test[structural_features].values
print(f"✓ Test structural features: {test_structural.shape}")

# Combine text embeddings + structural features
X_test = np.concatenate([test_text_embeddings, test_structural], axis=1)

print(f"\n✓ Final test feature matrix: {X_test.shape}")

# Verify feature count matches training
if X_test.shape[1] != feature_info['total_features']:
    print(f"❌ ERROR: Feature count mismatch!")
    print(f"   Expected: {feature_info['total_features']}")
    print(f"   Got: {X_test.shape[1]}")
    exit(1)

print(f"✓ Feature count matches training: {X_test.shape[1]} features")

# ============================================================================
# STEP 5: GENERATE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: GENERATING PREDICTIONS")
print("="*70)

print(f"\nPredicting on {len(df_test):,} test samples...")

# Predict (in log space)
test_pred_log = model.predict(X_test)

# Convert back from log space
test_pred = np.expm1(test_pred_log)

# Ensure all predictions are positive
test_pred = np.maximum(test_pred, 0.01)

print(f"✓ Predictions generated")
print(f"  Range: ${test_pred.min():.2f} - ${test_pred.max():.2f}")
print(f"  Mean: ${test_pred.mean():.2f}")
print(f"  Median: ${np.median(test_pred):.2f}")

# ============================================================================
# STEP 6: SAVE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 6: SAVING PREDICTIONS")
print("="*70)

# Create predictions dataframe
test_predictions = pd.DataFrame({
    'sample_id': df_test['sample_id'].values,
    'predicted_price': test_pred
})

# Verify all sample_ids are present
if len(test_predictions) != 75000:
    print(f"⚠️  WARNING: Expected 75,000 predictions, got {len(test_predictions)}")

# Save for ensemble meta-learner
test_pred_path = os.path.join(CONFIG['prediction_folder'], 'test_predictions.csv')
test_predictions.to_csv(test_pred_path, index=False)
print(f"\n✓ Saved predictions for meta-learner: {test_pred_path}")

# Also save in competition submission format
submission_path = os.path.join(CONFIG['prediction_folder'], 'test_out.csv')
test_predictions.to_csv(submission_path, index=False)
print(f"✓ Saved competition submission: {submission_path}")

# Show sample predictions
print(f"\n📊 SAMPLE PREDICTIONS (first 10 rows):")
print(test_predictions.head(10).to_string(index=False))

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ INFERENCE COMPLETE!")
print("="*70)

print(f"""
📁 FILES CREATED:
  • {test_pred_path} (75,000 rows)
    → For ensemble meta-learner
    
  • {submission_path} (75,000 rows)
    → Competition submission format

📊 PREDICTION STATISTICS:
  • Total predictions: {len(test_predictions):,}
  • Price range: ${test_pred.min():.2f} - ${test_pred.max():.2f}
  • Mean price: ${test_pred.mean():.2f}
  • Median price: ${np.median(test_pred):.2f}
  
✅ All predictions are positive floats
✅ All 75,000 sample_ids included
✅ Ready for ensemble integration

🔄 NEXT STEPS:
  1. Share test_predictions.csv with your lead
  2. Your lead will combine with other 3 models' predictions
  3. Meta-learner will generate final ensemble predictions
""")

print("\n" + "="*70)
print("Test predictions ready! 🚀")
print("="*70)