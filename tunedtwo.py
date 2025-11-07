"""
SBERT + CatBoost Regressor (Fine-Tuned)
========================================
Model: Text embeddings (SBERT) + Structural features -> CatBoost
Target: Log-transformed price (better for regression)
Experiment: Fine-tuning learning_rate for maximum SMAPE improvement.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
from datetime import datetime
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("="*70)
print("SBERT + CATBOOST TRAINING PIPELINE (FINE-TUNED)")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    # --- CHANGE 1: New folders for this fine-tuned experiment ---
    'checkpoint_folder': 'checkpoints/sbert_catboost_finetuned',
    'prediction_folder': 'predictions/sbert_catboost_finetuned',
    
    'train_size': 65000,
    'val_size': 10000,
    'sbert_model': 'all-MiniLM-L6-v2',
    
    # --- CHANGE 2: Fine-Tuned CatBoost parameters ---
    'catboost_params': {
        'iterations': 5000,          # Increased for the smaller learning rate
        'learning_rate': 0.05,       # Lowered for more precise learning
        'depth': 8,                  # Kept the same from the last successful run
        'l2_leaf_reg': 9,            # Kept the same from the last successful run
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 200,# Increased patience for slower learning
        'use_best_model': True
    }
}

# Create directories for the new experiment
Path(CONFIG['checkpoint_folder']).mkdir(parents=True, exist_ok=True)
Path(CONFIG['prediction_folder']).mkdir(parents=True, exist_ok=True)

# Save config
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f"\nConfiguration saved")
print(f"Checkpoints will be saved to: {CONFIG['checkpoint_folder']}")
print(f"Predictions will be saved to: {CONFIG['prediction_folder']}")

# ============================================================================
# DATA LOADING & PREPARATION (Identical to previous script)
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete_filtered.csv')
if not os.path.exists(train_complete_path):
    print(f"\nERROR: Filtered data not found. Please create it first.")
    exit(1)

df_full = pd.read_csv(train_complete_path)
print(f"\nLoaded data source: {os.path.basename(train_complete_path)} with shape: {df_full.shape}")

df_train = df_full.iloc[:CONFIG['train_size']].copy()
df_val = df_full.iloc[CONFIG['train_size']:CONFIG['train_size']+CONFIG['val_size']].copy()

print(f"\nTraining set: {df_train.shape}")
print(f"Validation set: {df_val.shape}")

# ============================================================================
# FEATURE ENGINEERING & TRAINING (Identical to previous script)
# ============================================================================
print("\n" + "="*70)
print("STEP 2 & 3: FEATURE ENGINEERING")
print("="*70)

sbert_model = SentenceTransformer(CONFIG['sbert_model'])
train_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'train_text_embeddings.npy')
val_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'val_text_embeddings.npy')

if os.path.exists(train_embeddings_path):
    train_text_embeddings = np.load(train_embeddings_path)
    val_text_embeddings = np.load(val_embeddings_path)
    print("Loaded cached embeddings from new folder.")
else:
    print("Generating new embeddings...")
    train_texts = df_train['catalog_content'].fillna('').tolist()
    train_text_embeddings = sbert_model.encode(train_texts, show_progress_bar=True, batch_size=32)
    val_texts = df_val['catalog_content'].fillna('').tolist()
    val_text_embeddings = sbert_model.encode(val_texts, show_progress_bar=True, batch_size=32)
    np.save(train_embeddings_path, train_text_embeddings)
    np.save(val_embeddings_path, val_text_embeddings)
    print("Embeddings generated and cached in new folder.")

structural_features = ['Normalized_Value', 'Pack_Quantity_Log', 'Brand_BTE'] + [col for col in df_train.columns if col.startswith('Unit_')]
train_structural = df_train[structural_features].values
val_structural = df_val[structural_features].values
X_train = np.concatenate([train_text_embeddings, train_structural], axis=1)
X_val = np.concatenate([val_text_embeddings, val_structural], axis=1)
y_train = np.log1p(df_train['price'].values)
y_val = np.log1p(df_val['price'].values)
print(f"Feature matrix created with shape: {X_train.shape}")

print("\n" + "="*70)
print("STEP 4: TRAINING CATBOOST REGRESSOR")
print("="*70)

train_pool = Pool(X_train, y_train)
val_pool = Pool(X_val, y_val)
model = CatBoostRegressor(**CONFIG['catboost_params'])

print("\nStarting fine-tuned training...")
model.fit(train_pool, eval_set=val_pool, verbose=100)

print(f"\nTraining complete!")
print(f"Best iteration: {model.get_best_iteration()}")
print(f"Best validation RMSE: {model.get_best_score()['validation']['RMSE']:.4f}")

# ============================================================================
# SAVING & EVALUATION (Identical to previous script)
# ============================================================================
print("\n" + "="*70)
print("STEP 5, 6, & 7: SAVING AND EVALUATION")
print("="*70)

best_model_path = os.path.join(CONFIG['checkpoint_folder'], 'best_model.cbm')
model.save_model(best_model_path)
print(f"Best model saved to: {best_model_path}")

# ... (Saving metadata files) ...
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f: json.dump(CONFIG, f, indent=2)
with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'w') as f: json.dump({'structural_features': structural_features}, f, indent=2)

def calculate_smape(actual, predicted):
    return 100 * np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted)))

val_pred_log = model.predict(X_val)
val_pred = np.expm1(val_pred_log)
val_pred = np.maximum(val_pred, 0.01)
val_actual = df_val['price'].values
val_smape = calculate_smape(val_actual, val_pred)
print(f"\nVALIDATION SMAPE: {val_smape:.2f}%")

metrics = {'validation': {'smape': float(val_smape)}, 'best_iteration': int(model.get_best_iteration()), 'training_time': str(datetime.now())}
with open(os.path.join(CONFIG['checkpoint_folder'], 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"Metrics saved.")

print("\n" + "="*70)
print("✅ FINE-TUNED TRAINING RUN COMPLETE!")
print("="*70)