"""
SBERT + CatBoost Regressor (Experiment: LR=0.01, Iter=8000)
============================================================
Model: Text embeddings (SBERT) + Structural features -> CatBoost
Target: Log-transformed price
Experiment: learning_rate=0.03, iterations=8000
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
print("EXPERIMENT: LR=0.01, ITERATIONS=8000")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    # --- New unique folders for this experiment ---
    'checkpoint_folder': 'checkpoints/sbert_catboost_exp_lr001_iter8000',
    'prediction_folder': 'predictions/sbert_catboost_exp_lr001_iter8000',
    
    'train_size': 65000,
    'val_size': 10000,
    'sbert_model': 'all-MiniLM-L6-v2',
    
    # --- Experiment parameters ---
    'catboost_params': {
        'iterations': 8000,          # CHANGED: Increased from 5000
        'learning_rate': 0.01,       # CHANGED: From 0.05 to 0.03
        'depth': 8,
        'l2_leaf_reg': 9,
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 200,
        'use_best_model': True
    }
}

# Create directories
Path(CONFIG['checkpoint_folder']).mkdir(parents=True, exist_ok=True)
Path(CONFIG['prediction_folder']).mkdir(parents=True, exist_ok=True)

# Save config
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f"\n✓ Configuration saved")
print(f"✓ Checkpoints: {CONFIG['checkpoint_folder']}")
print(f"✓ Predictions: {CONFIG['prediction_folder']}")
print(f"\n⚙️  Experiment Parameters:")
print(f"  Learning rate: {CONFIG['catboost_params']['learning_rate']}")
print(f"  Iterations: {CONFIG['catboost_params']['iterations']}")
print(f"  Depth: {CONFIG['catboost_params']['depth']}")
print(f"  L2 regularization: {CONFIG['catboost_params']['l2_leaf_reg']}")

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING DATA")
print("="*70)

train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete_filtered.csv')
if not os.path.exists(train_complete_path):
    print(f"\n❌ ERROR: Filtered data not found.")
    exit(1)

df_full = pd.read_csv(train_complete_path)
print(f"\n✓ Loaded: {os.path.basename(train_complete_path)}")
print(f"✓ Shape: {df_full.shape}")

df_train = df_full.iloc[:CONFIG['train_size']].copy()
df_val = df_full.iloc[CONFIG['train_size']:CONFIG['train_size']+CONFIG['val_size']].copy()

print(f"\n✓ Training set: {df_train.shape}")
print(f"✓ Validation set: {df_val.shape}")
print(f"✓ Price range: ${df_train['price'].min():.2f} - ${df_train['price'].max():.2f}")

# ============================================================================
# STEP 2 & 3: FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*70)
print("STEP 2 & 3: FEATURE ENGINEERING")
print("="*70)

sbert_model = SentenceTransformer(CONFIG['sbert_model'])
train_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'train_text_embeddings.npy')
val_embeddings_path = os.path.join(CONFIG['checkpoint_folder'], 'val_text_embeddings.npy')

# Try to load from main checkpoint folder first
main_train_emb = 'checkpoints/sbert_catboost_finetuned/train_text_embeddings.npy'
main_val_emb = 'checkpoints/sbert_catboost_finetuned/val_text_embeddings.npy'

if os.path.exists(train_embeddings_path):
    train_text_embeddings = np.load(train_embeddings_path)
    val_text_embeddings = np.load(val_embeddings_path)
    print("✓ Loaded cached embeddings from experiment folder")
elif os.path.exists(main_train_emb):
    train_text_embeddings = np.load(main_train_emb)
    val_text_embeddings = np.load(main_val_emb)
    # Cache in this experiment's folder
    np.save(train_embeddings_path, train_text_embeddings)
    np.save(val_embeddings_path, val_text_embeddings)
    print("✓ Loaded embeddings from finetuned folder and cached")
else:
    print("Generating new embeddings...")
    train_texts = df_train['catalog_content'].fillna('').tolist()
    train_text_embeddings = sbert_model.encode(train_texts, show_progress_bar=True, batch_size=32)
    val_texts = df_val['catalog_content'].fillna('').tolist()
    val_text_embeddings = sbert_model.encode(val_texts, show_progress_bar=True, batch_size=32)
    np.save(train_embeddings_path, train_text_embeddings)
    np.save(val_embeddings_path, val_text_embeddings)
    print("✓ Embeddings generated and cached")

structural_features = ['Normalized_Value', 'Pack_Quantity_Log', 'Brand_BTE'] + \
                     [col for col in df_train.columns if col.startswith('Unit_')]

train_structural = df_train[structural_features].values
val_structural = df_val[structural_features].values

X_train = np.concatenate([train_text_embeddings, train_structural], axis=1)
X_val = np.concatenate([val_text_embeddings, val_structural], axis=1)

y_train = np.log1p(df_train['price'].values)
y_val = np.log1p(df_val['price'].values)

print(f"\n✓ Feature matrix: {X_train.shape}")
print(f"✓ Using {len(structural_features)} structural features")

# ============================================================================
# STEP 4: TRAIN CATBOOST
# ============================================================================

print("\n" + "="*70)
print("STEP 4: TRAINING CATBOOST REGRESSOR")
print("="*70)

train_pool = Pool(X_train, y_train)
val_pool = Pool(X_val, y_val)
model = CatBoostRegressor(**CONFIG['catboost_params'])

print("\n🚀 Starting training with new parameters...")
print(f"   This may take longer due to {CONFIG['catboost_params']['iterations']} iterations")

start_time = datetime.now()
model.fit(train_pool, eval_set=val_pool, verbose=100)
training_time = (datetime.now() - start_time).total_seconds()

print(f"\n✓ Training complete!")
print(f"✓ Training time: {training_time:.1f} seconds ({training_time/60:.1f} minutes)")
print(f"✓ Best iteration: {model.get_best_iteration()}")
print(f"✓ Best validation RMSE: {model.get_best_score()['validation']['RMSE']:.4f}")

# ============================================================================
# STEP 5, 6, & 7: SAVING AND EVALUATION
# ============================================================================

print("\n" + "="*70)
print("STEP 5, 6, & 7: SAVING AND EVALUATION")
print("="*70)

best_model_path = os.path.join(CONFIG['checkpoint_folder'], 'best_model.cbm')
model.save_model(best_model_path)
print(f"✓ Model saved: {best_model_path}")

# Save feature info
with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'w') as f:
    json.dump({'structural_features': structural_features}, f, indent=2)

# Calculate metrics
def calculate_smape(actual, predicted):
    return 100 * np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted)))

# Train predictions
train_pred_log = model.predict(X_train)
train_pred = np.expm1(train_pred_log)
train_pred = np.maximum(train_pred, 0.01)
train_actual = df_train['price'].values

train_mae = mean_absolute_error(train_actual, train_pred)
train_rmse = np.sqrt(mean_squared_error(train_actual, train_pred))
train_smape = calculate_smape(train_actual, train_pred)
train_r2 = r2_score(train_actual, train_pred)

# Validation predictions
val_pred_log = model.predict(X_val)
val_pred = np.expm1(val_pred_log)
val_pred = np.maximum(val_pred, 0.01)
val_actual = df_val['price'].values

val_mae = mean_absolute_error(val_actual, val_pred)
val_rmse = np.sqrt(mean_squared_error(val_actual, val_pred))
val_smape = calculate_smape(val_actual, val_pred)
val_r2 = r2_score(val_actual, val_pred)

print("\n📊 TRAINING SET METRICS:")
print(f"  MAE:   ${train_mae:.2f}")
print(f"  RMSE:  ${train_rmse:.2f}")
print(f"  SMAPE: {train_smape:.2f}%")
print(f"  R²:    {train_r2:.4f}")

print("\n📊 VALIDATION SET METRICS:")
print(f"  MAE:   ${val_mae:.2f}")
print(f"  RMSE:  ${val_rmse:.2f}")
print(f"  SMAPE: {val_smape:.4f}% ⭐")
print(f"  R²:    {val_r2:.4f}")

# Compare with previous best
print("\n📊 COMPARISON WITH PREVIOUS EXPERIMENTS:")
print(f"  Finetuned model: 50.7102% SMAPE")
print(f"  This experiment: {val_smape:.4f}% SMAPE")
improvement = 50.7102 - val_smape
print(f"  Change: {improvement:+.4f} percentage points")

if improvement > 0:
    print(f"  ✅ IMPROVEMENT! New best model! 🎉")
else:
    print(f"  ⚠️  Previous model was better")

# Save metrics
metrics = {
    'experiment': 'lr003_iter8000',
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
    'training_time_seconds': float(training_time),
    'training_time': str(datetime.now())
}

with open(os.path.join(CONFIG['checkpoint_folder'], 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

# Save predictions
train_predictions = pd.DataFrame({
    'sample_id': df_train['sample_id'],
    'predicted_price': train_pred
})
train_predictions.to_csv(os.path.join(CONFIG['prediction_folder'], 'train_predictions.csv'), index=False)

val_predictions = pd.DataFrame({
    'sample_id': df_val['sample_id'],
    'predicted_price': val_pred
})
val_predictions.to_csv(os.path.join(CONFIG['prediction_folder'], 'val_predictions.csv'), index=False)

print(f"\n✓ Predictions saved")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ EXPERIMENT COMPLETE!")
print("="*70)

print(f"""
📊 FINAL VALIDATION SMAPE: {val_smape:.4f}%

📁 FILES SAVED:
  • {best_model_path}
  • {CONFIG['checkpoint_folder']}/metrics.json
  • {CONFIG['prediction_folder']}/train_predictions.csv
  • {CONFIG['prediction_folder']}/val_predictions.csv

🎯 NEXT STEPS:
  1. If SMAPE improved, run inference on test set
  2. If not, try different hyperparameters
  3. Compare all experiments with compare_all_models.py
""")

print("\n" + "="*70)
print("Ready for test inference or next experiment! 🚀")
print("="*70)
