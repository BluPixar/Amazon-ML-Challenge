"""
SBERT + CatBoost Regressor
===========================
Model: Text embeddings (SBERT) + Structural features → CatBoost
Training: First 65,000 rows
Validation: Last 10,000 rows
Target: Log-transformed price (better for regression)
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
import pickle
from datetime import datetime

# Text embedding
from sentence_transformers import SentenceTransformer

# CatBoost
from catboost import CatBoostRegressor, Pool

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("="*70)
print("SBERT + CATBOOST TRAINING PIPELINE")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    'checkpoint_folder': 'checkpoints/sbert_catboost',
    'prediction_folder': 'predictions/sbert_catboost',
    
    # Data split (as per your lead's requirement)
    'train_size': 65000,
    'val_size': 10000,
    
    # SBERT model
    'sbert_model': 'all-MiniLM-L6-v2',  # Fast and effective
    # Alternative: 'all-mpnet-base-v2' (more accurate but slower)
    
    # CatBoost parameters
    'catboost_params': {
        'iterations': 5000,
        'learning_rate': None,  # Will be auto-tuned
        'depth': 8,
        'l2_leaf_reg': 3,
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',  # Change to 'GPU' if available
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 100,
        'use_best_model': True
    }
}

# Create directories
Path(CONFIG['checkpoint_folder']).mkdir(parents=True, exist_ok=True)
Path(CONFIG['checkpoint_folder'] + '/epochs').mkdir(parents=True, exist_ok=True)
Path(CONFIG['prediction_folder']).mkdir(parents=True, exist_ok=True)

# Save config
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f"\n✓ Configuration saved")
print(f"✓ Checkpoints will be saved to: {CONFIG['checkpoint_folder']}")
print(f"✓ Predictions will be saved to: {CONFIG['prediction_folder']}")

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

# Load the merged dataset with engineered features
# OPTION 1: Use filtered data (removes extreme outliers - better SMAPE)
train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete_filtered.csv')

# OPTION 2: Use original data (keeps all data - for ensemble diversity)
# train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete.csv')

if not os.path.exists(train_complete_path):
    print(f"\n❌ ERROR: {train_complete_path} not found!")
    # Fallback to original if filtered doesn't exist
    train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete.csv')
    if not os.path.exists(train_complete_path):
        print(f"   Run the merge script first to create train_complete.csv")
        exit(1)
    else:
        print(f"   Using original unfiltered data instead")
        print(f"   To use filtered data, run: python quick_fix_outliers.py")

df_full = pd.read_csv(train_complete_path)
print(f"\n✓ Loaded train_complete.csv: {df_full.shape}")
print(f"✓ Columns: {df_full.columns.tolist()}")

# Split into train (65k) and validation (10k)
df_train = df_full.iloc[:CONFIG['train_size']].copy()
df_val = df_full.iloc[CONFIG['train_size']:CONFIG['train_size']+CONFIG['val_size']].copy()

print(f"\n✓ Training set: {df_train.shape}")
print(f"✓ Validation set: {df_val.shape}")

# Verify target variable
print(f"\n✓ Target variable stats (train):")
print(f"  Price range: ${df_train['price'].min():.2f} - ${df_train['price'].max():.2f}")
print(f"  Price mean: ${df_train['price'].mean():.2f}")
print(f"  Price median: ${df_train['price'].median():.2f}")

# ============================================================================
# STEP 2: EXTRACT TEXT EMBEDDINGS (SBERT)
# ============================================================================

print("\n" + "="*70)
print("STEP 2: GENERATING TEXT EMBEDDINGS")
print("="*70)

print(f"\nLoading SBERT model: {CONFIG['sbert_model']}...")
sbert_model = SentenceTransformer(CONFIG['sbert_model'])
print(f"✓ SBERT model loaded")
print(f"✓ Embedding dimension: {sbert_model.get_sentence_embedding_dimension()}")

# Check if embeddings already cached
train_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'train_text_embeddings.npy')
val_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'val_text_embeddings.npy')

# Check if cached embeddings match current data size
embeddings_valid = False
if os.path.exists(train_embeddings_path) and os.path.exists(val_embeddings_path):
    try:
        cached_train = np.load(train_embeddings_path)
        cached_val = np.load(val_embeddings_path)
        if cached_train.shape[0] == len(df_train) and cached_val.shape[0] == len(df_val):
            embeddings_valid = True
            print(f"\n✓ Loading cached embeddings...")
            train_text_embeddings = cached_train
            val_text_embeddings = cached_val
            print(f"✓ Loaded train embeddings: {train_text_embeddings.shape}")
            print(f"✓ Loaded val embeddings: {val_text_embeddings.shape}")
        else:
            print(f"\n⚠️  Cached embeddings size mismatch - regenerating...")
            print(f"   Cached: train={cached_train.shape[0]}, val={cached_val.shape[0]}")
            print(f"   Current: train={len(df_train)}, val={len(df_val)}")
    except:
        print(f"\n⚠️  Error loading cached embeddings - regenerating...")

if not embeddings_valid:
    print(f"\nGenerating embeddings for training set...")
    train_texts = df_train['catalog_content'].fillna('').tolist()
    train_text_embeddings = sbert_model.encode(
        train_texts,
        show_progress_bar=True,
        batch_size=32
    )
    
    print(f"\nGenerating embeddings for validation set...")
    val_texts = df_val['catalog_content'].fillna('').tolist()
    val_text_embeddings = sbert_model.encode(
        val_texts,
        show_progress_bar=True,
        batch_size=32
    )
    
    # Cache embeddings for future runs
    np.save(train_embeddings_path, train_text_embeddings)
    np.save(val_embeddings_path, val_text_embeddings)
    print(f"\n✓ Embeddings cached for future runs")

print(f"\n✓ Train text embeddings: {train_text_embeddings.shape}")
print(f"✓ Val text embeddings: {val_text_embeddings.shape}")

# ============================================================================
# STEP 3: PREPARE FEATURE MATRIX
# ============================================================================

print("\n" + "="*70)
print("STEP 3: PREPARING FEATURE MATRIX")
print("="*70)

# Define structural features (engineered from train_complete.csv)
structural_features = [
    'Normalized_Value',
    'Pack_Quantity_Log',
    'Brand_BTE'
] + [col for col in df_train.columns if col.startswith('Unit_')]

print(f"\n✓ Using {len(structural_features)} structural features:")
print(f"  {structural_features}")

# Extract structural features
train_structural = df_train[structural_features].values
val_structural = df_val[structural_features].values

print(f"\n✓ Train structural features: {train_structural.shape}")
print(f"✓ Val structural features: {val_structural.shape}")

# Combine text embeddings + structural features
X_train = np.concatenate([train_text_embeddings, train_structural], axis=1)
X_val = np.concatenate([val_text_embeddings, val_structural], axis=1)

print(f"\n✓ Final feature matrix:")
print(f"  Train: {X_train.shape} ({train_text_embeddings.shape[1]} text + {train_structural.shape[1]} structural)")
print(f"  Val: {X_val.shape}")

# Target variable (log-transformed for better regression)
y_train = np.log1p(df_train['price'].values)
y_val = np.log1p(df_val['price'].values)

print(f"\n✓ Target variable (log-transformed):")
print(f"  Train: {y_train.shape}, range [{y_train.min():.3f}, {y_train.max():.3f}]")
print(f"  Val: {y_val.shape}, range [{y_val.min():.3f}, {y_val.max():.3f}]")

# ============================================================================
# STEP 4: TRAIN CATBOOST WITH AUTO LEARNING RATE
# ============================================================================

print("\n" + "="*70)
print("STEP 4: TRAINING CATBOOST REGRESSOR")
print("="*70)

# Create CatBoost Pool objects for efficient training
train_pool = Pool(X_train, y_train)
val_pool = Pool(X_val, y_val)

print(f"\n✓ Created CatBoost Pools")

# Initialize model
model = CatBoostRegressor(**CONFIG['catboost_params'])

print(f"\n✓ CatBoost configuration:")
for key, value in CONFIG['catboost_params'].items():
    if value is not None:
        print(f"  {key}: {value}")

print(f"\n🚀 Starting training...")
print(f"   Training will use early stopping (patience=100)")
print(f"   Learning rate will be auto-tuned by CatBoost")

# Train with validation monitoring
model.fit(
    train_pool,
    eval_set=val_pool,
    verbose=100,
    plot=False
)

print(f"\n✓ Training complete!")
print(f"✓ Best iteration: {model.get_best_iteration()}")
print(f"✓ Best validation RMSE: {model.get_best_score()['validation']['RMSE']:.4f}")

# ============================================================================
# STEP 5: SAVE MODEL CHECKPOINT
# ============================================================================

print("\n" + "="*70)
print("STEP 5: SAVING MODEL CHECKPOINT")
print("="*70)

# Save the best model
best_model_path = os.path.join(CONFIG['checkpoint_folder'], 'best_model.cbm')
model.save_model(best_model_path)
print(f"\n✓ Best model saved: {best_model_path}")

# Save SBERT model reference (for inference)
sbert_info = {
    'model_name': CONFIG['sbert_model'],
    'embedding_dim': sbert_model.get_sentence_embedding_dimension()
}
with open(os.path.join(CONFIG['checkpoint_folder'], 'sbert_info.json'), 'w') as f:
    json.dump(sbert_info, f, indent=2)

# Save feature names for reference
feature_info = {
    'text_embedding_dim': train_text_embeddings.shape[1],
    'structural_features': structural_features,
    'total_features': X_train.shape[1]
}
with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'w') as f:
    json.dump(feature_info, f, indent=2)

print(f"✓ Model metadata saved")

# ============================================================================
# STEP 6: GENERATE PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("STEP 6: GENERATING PREDICTIONS")
print("="*70)

# Predict on train set (for meta-learner)
print(f"\nGenerating predictions on training set...")
train_pred_log = model.predict(X_train)
train_pred = np.expm1(train_pred_log)  # Convert back from log space

# Ensure predictions are positive
train_pred = np.maximum(train_pred, 0.01)

train_predictions = pd.DataFrame({
    'sample_id': df_train['sample_id'].values,
    'predicted_price': train_pred
})

train_pred_path = os.path.join(CONFIG['prediction_folder'], 'train_predictions.csv')
train_predictions.to_csv(train_pred_path, index=False)
print(f"✓ Saved: {train_pred_path}")

# Predict on validation set
print(f"\nGenerating predictions on validation set...")
val_pred_log = model.predict(X_val)
val_pred = np.expm1(val_pred_log)
val_pred = np.maximum(val_pred, 0.01)

val_predictions = pd.DataFrame({
    'sample_id': df_val['sample_id'].values,
    'predicted_price': val_pred
})

val_pred_path = os.path.join(CONFIG['prediction_folder'], 'val_predictions.csv')
val_predictions.to_csv(val_pred_path, index=False)
print(f"✓ Saved: {val_pred_path}")

# ============================================================================
# STEP 7: CALCULATE METRICS
# ============================================================================

print("\n" + "="*70)
print("STEP 7: EVALUATION METRICS")
print("="*70)

def calculate_smape(actual, predicted):
    """Calculate SMAPE (Symmetric Mean Absolute Percentage Error)"""
    return 100 * np.mean(np.abs(predicted - actual) / ((np.abs(actual) + np.abs(predicted)) / 2))

# Training metrics
train_actual = df_train['price'].values
train_mae = mean_absolute_error(train_actual, train_pred)
train_rmse = np.sqrt(mean_squared_error(train_actual, train_pred))
train_smape = calculate_smape(train_actual, train_pred)
train_r2 = r2_score(train_actual, train_pred)

print(f"\n📊 TRAINING SET METRICS:")
print(f"  MAE:   ${train_mae:.2f}")
print(f"  RMSE:  ${train_rmse:.2f}")
print(f"  SMAPE: {train_smape:.2f}%")
print(f"  R²:    {train_r2:.4f}")

# Validation metrics
val_actual = df_val['price'].values
val_mae = mean_absolute_error(val_actual, val_pred)
val_rmse = np.sqrt(mean_squared_error(val_actual, val_pred))
val_smape = calculate_smape(val_actual, val_pred)
val_r2 = r2_score(val_actual, val_pred)

print(f"\n📊 VALIDATION SET METRICS:")
print(f"  MAE:   ${val_mae:.2f}")
print(f"  RMSE:  ${val_rmse:.2f}")
print(f"  SMAPE: {val_smape:.2f}% ⭐ (Competition metric)")
print(f"  R²:    {val_r2:.4f}")

# Save metrics
metrics = {
    'train': {
        'mae': float(train_mae),
        'rmse': float(train_rmse),
        'smape': float(train_smape),
        'r2': float(train_r2)
    },
    'validation': {
        'mae': float(val_mae),
        'rmse': float(val_rmse),
        'smape': float(val_smape),
        'r2': float(val_r2)
    },
    'best_iteration': int(model.get_best_iteration()),
    'training_time': str(datetime.now())
}

with open(os.path.join(CONFIG['checkpoint_folder'], 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n✓ Metrics saved to: {CONFIG['checkpoint_folder']}/metrics.json")

# ============================================================================
# STEP 8: FEATURE IMPORTANCE
# ============================================================================

print("\n" + "="*70)
print("STEP 8: FEATURE IMPORTANCE")
print("="*70)

feature_importance = model.get_feature_importance()
feature_names = [f'text_emb_{i}' for i in range(train_text_embeddings.shape[1])] + structural_features

# Get top 20 most important features
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

print(f"\n📊 TOP 20 MOST IMPORTANT FEATURES:")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(os.path.join(CONFIG['checkpoint_folder'], 'feature_importance.csv'), index=False)
print(f"\n✓ Full feature importance saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)

print(f"""
📁 FILES CREATED:
  Checkpoints:
    • {best_model_path}
    • {CONFIG['checkpoint_folder']}/sbert_info.json
    • {CONFIG['checkpoint_folder']}/feature_info.json
    • {CONFIG['checkpoint_folder']}/metrics.json
    • {CONFIG['checkpoint_folder']}/feature_importance.csv
    
  Predictions:
    • {train_pred_path} (65,000 rows)
    • {val_pred_path} (10,000 rows)

📊 PERFORMANCE:
  Validation SMAPE: {val_smape:.2f}% (lower is better)
  
🔄 NEXT STEPS FOR ENSEMBLE:
  1. Share your prediction files with your lead
  2. Your lead will combine predictions from all 4 models
  3. Meta-learner will be trained on combined predictions
  
🎯 FOR TEST SET INFERENCE:
  Run the inference script with test.csv to generate test_predictions.csv
""")

print("\n" + "="*70)
print("Model ready for ensemble integration!")
print("="*70)