"""
SBERT + CatBoost Regressor (Hyperparameter Tuned)
==================================================
Model: Text embeddings (SBERT) + Structural features → CatBoost
Target: Log-transformed price (better for regression)
Experiment: Tuning learning_rate, depth, and l2_leaf_reg for better SMAPE.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
from datetime import datetime

# Text embedding
from sentence_transformers import SentenceTransformer

# CatBoost
from catboost import CatBoostRegressor, Pool

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("="*70)
print("SBERT + CATBOOST TRAINING PIPELINE (TUNED)")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    # --- CHANGE 1: New folders for this experiment ---
    'checkpoint_folder': 'checkpoints/sbert_catboost_tuned',
    'prediction_folder': 'predictions/sbert_catboost_tuned',
    
    # Data split
    'train_size': 65000,
    'val_size': 10000,
    
    # SBERT model
    'sbert_model': 'all-MiniLM-L6-v2',
    
    # --- CHANGE 2: Tuned CatBoost parameters ---
    'catboost_params': {
        'iterations': 5000,
        'learning_rate': 0.05,  # Set a specific, smaller learning rate for potentially better accuracy
        'depth': 7,             # Reduced depth slightly to combat overfitting
        'l2_leaf_reg': 5,       # Increased regularization to help the model generalize better
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 150, # Increased patience slightly for the smaller learning rate
        'use_best_model': True
    }
}

# Create directories for the new experiment
Path(CONFIG['checkpoint_folder']).mkdir(parents=True, exist_ok=True)
Path(os.path.join(CONFIG['checkpoint_folder'], 'epochs')).mkdir(parents=True, exist_ok=True)
Path(CONFIG['prediction_folder']).mkdir(parents=True, exist_ok=True)

# Save config
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f"\nConfiguration saved")
print(f"Checkpoints will be saved to: {CONFIG['checkpoint_folder']}")
print(f"Predictions will be saved to: {CONFIG['prediction_folder']}")

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

# Using the filtered data which gave the best results
train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete_filtered.csv')

if not os.path.exists(train_complete_path):
    print(f"\nERROR: {train_complete_path} not found!")
    train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete.csv')
    if not os.path.exists(train_complete_path):
        print(f"   Run the merge script first to create train_complete.csv")
        exit(1)
    else:
        print(f"   Using original unfiltered data instead")
        print(f"   To use filtered data, run: python quick_fix_outliers.py")

df_full = pd.read_csv(train_complete_path)
print(f"\nLoaded data source: {os.path.basename(train_complete_path)} with shape: {df_full.shape}")
print(f"Columns: {df_full.columns.tolist()}")

# Split into train and validation
df_train = df_full.iloc[:CONFIG['train_size']].copy()
df_val = df_full.iloc[CONFIG['train_size']:CONFIG['train_size']+CONFIG['val_size']].copy()

print(f"\nTraining set: {df_train.shape}")
print(f"Validation set: {df_val.shape}")

# Verify target variable
print(f"\nTarget variable stats (train):")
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
print(f"SBERT model loaded")
print(f"Embedding dimension: {sbert_model.get_sentence_embedding_dimension()}")

# Embeddings will be cached in the new checkpoint folder
train_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'train_text_embeddings.npy')
val_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'val_text_embeddings.npy')

if os.path.exists(train_embeddings_path) and os.path.exists(val_embeddings_path):
    print(f"\nLoading cached embeddings...")
    train_text_embeddings = np.load(train_embeddings_path)
    val_text_embeddings = np.load(val_embeddings_path)
    print(f"Loaded train embeddings: {train_text_embeddings.shape}")
    print(f"Loaded val embeddings: {val_text_embeddings.shape}")
else:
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
    
    np.save(train_embeddings_path, train_text_embeddings)
    np.save(val_embeddings_path, val_text_embeddings)
    print(f"\nEmbeddings cached for future runs in new folder")

print(f"\nTrain text embeddings: {train_text_embeddings.shape}")
print(f"Val text embeddings: {val_text_embeddings.shape}")

# ============================================================================
# STEP 3: PREPARE FEATURE MATRIX
# ============================================================================

print("\n" + "="*70)
print("STEP 3: PREPARING FEATURE MATRIX")
print("="*70)

structural_features = [
    'Normalized_Value',
    'Pack_Quantity_Log',
    'Brand_BTE'
] + [col for col in df_train.columns if col.startswith('Unit_')]

print(f"\nUsing {len(structural_features)} structural features:")
print(f"  {structural_features}")

train_structural = df_train[structural_features].values
val_structural = df_val[structural_features].values

print(f"\nTrain structural features: {train_structural.shape}")
print(f"Val structural features: {val_structural.shape}")

X_train = np.concatenate([train_text_embeddings, train_structural], axis=1)
X_val = np.concatenate([val_text_embeddings, val_structural], axis=1)

print(f"\nFinal feature matrix:")
print(f"  Train: {X_train.shape}")
print(f"  Val: {X_val.shape}")

y_train = np.log1p(df_train['price'].values)
y_val = np.log1p(df_val['price'].values)

print(f"\nTarget variable (log-transformed):")
print(f"  Train: {y_train.shape}")
print(f"  Val: {y_val.shape}")

# ============================================================================
# STEP 4: TRAIN CATBOOST WITH AUTO LEARNING RATE
# =_==========================================================================

print("\n" + "="*70)
print("STEP 4: TRAINING CATBOOST REGRESSOR")
print("="*70)

train_pool = Pool(X_train, y_train)
val_pool = Pool(X_val, y_val)

print(f"\nCreated CatBoost Pools")

model = CatBoostRegressor(**CONFIG['catboost_params'])

print(f"\nCatBoost configuration:")
for key, value in CONFIG['catboost_params'].items():
    if value is not None:
        print(f"  {key}: {value}")

print(f"\nStarting training...")
print(f"   Training will use early stopping (patience={CONFIG['catboost_params']['early_stopping_rounds']})")

model.fit(
    train_pool,
    eval_set=val_pool,
    verbose=100,
    plot=False
)

print(f"\nTraining complete!")
print(f"Best iteration: {model.get_best_iteration()}")
print(f"Best validation RMSE: {model.get_best_score()['validation']['RMSE']:.4f}")

# ============================================================================
# STEP 5: SAVE MODEL CHECKPOINT
# ============================================================================

print("\n" + "="*70)
print("STEP 5: SAVING MODEL CHECKPOINT")
print("="*70)

best_model_path = os.path.join(CONFIG['checkpoint_folder'], 'best_model.cbm')
model.save_model(best_model_path)
print(f"\nBest model saved: {best_model_path}")

sbert_info = {
    'model_name': CONFIG['sbert_model'],
    'embedding_dim': sbert_model.get_sentence_embedding_dimension()
}
with open(os.path.join(CONFIG['checkpoint_folder'], 'sbert_info.json'), 'w') as f:
    json.dump(sbert_info, f, indent=2)

feature_info = {
    'text_embedding_dim': train_text_embeddings.shape[1],
    'structural_features': structural_features,
    'total_features': X_train.shape[1]
}
with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'w') as f:
    json.dump(feature_info, f, indent=2)

print(f"Model metadata saved")

# ============================================================================
# STEP 6: GENERATE PREDICTIONS & STEP 7: CALCULATE METRICS
# ============================================================================

print("\n" + "="*70)
print("STEP 6 & 7: PREDICTIONS AND METRICS")
print("="*70)

def calculate_smape(actual, predicted):
    return 100 * np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted)))

val_pred_log = model.predict(X_val)
val_pred = np.expm1(val_pred_log)
val_pred = np.maximum(val_pred, 0.01)

val_actual = df_val['price'].values
val_mae = mean_absolute_error(val_actual, val_pred)
val_rmse = np.sqrt(mean_squared_error(val_actual, val_pred))
val_smape = calculate_smape(val_actual, val_pred)
val_r2 = r2_score(val_actual, val_pred)

print(f"\nVALIDATION SET METRICS:")
print(f"  MAE:   ${val_mae:.2f}")
print(f"  RMSE:  ${val_rmse:.2f}")
print(f"  SMAPE: {val_smape:.2f}% (Competition metric)")
print(f"  R²:    {val_r2:.4f}")

metrics = {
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

print(f"\nMetrics saved to: {CONFIG['checkpoint_folder']}/metrics.json")

print("\n" + "="*70)
print("✅ TUNED TRAINING RUN COMPLETE!")
print("="*70)