# train_model.py

import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
from datetime import datetime
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================================================================
# CONFIGURATION
# =============================================================================
# All settings are managed here for easy modification.

CONFIG = {
    'dataset_folder': 'dataset',
    'checkpoint_folder': 'checkpoints/sbert_catboost_clean',
    'sbert_model': 'all-MiniLM-L6-v2',
    'train_size': 65000,
    'val_size': 10000,
    'catboost_params': {
        'iterations': 5000,
        'learning_rate': 0.05, # A specific learning rate can sometimes be better than None
        'depth': 8,
        'l2_leaf_reg': 3,
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 100,
        'use_best_model': True
    },
    'checkpoint_interval': 500  # Save model every N iterations
}

# --- Create necessary folders ---
Path(CONFIG['checkpoint_folder']).mkdir(parents=True, exist_ok=True)
Path(os.path.join(CONFIG['checkpoint_folder'], 'epochs')).mkdir(parents=True, exist_ok=True)

# --- Save configuration for this run ---
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=4)

print("=" * 70)
print("SBERT + CATBOOST TRAINING SCRIPT (LEAKAGE REMOVED)")
print("=" * 70)

# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================

print("\nLoading and preparing data...")
train_complete_path = os.path.join(CONFIG['dataset_folder'], 'train_complete.csv')
df_full = pd.read_csv(train_complete_path)
print(f"Loaded full dataset with shape: {df_full.shape}")

# --- CRITICAL: Remove Data Leakage Columns ---
leak_cols = ["log_ppu_ratio", "target_log_price"]
cols_to_drop = [col for col in leak_cols if col in df_full.columns]
if cols_to_drop:
    df_full.drop(columns=cols_to_drop, inplace=True)
    print(f"Successfully removed leakage columns: {cols_to_drop}")
else:
    print("No leakage columns found to remove.")

# --- Split into Training and Validation Sets ---
df_train = df_full.iloc[:CONFIG['train_size']].copy()
df_val = df_full.iloc[CONFIG['train_size']:CONFIG['train_size'] + CONFIG['val_size']].copy()
print(f"Train shape: {df_train.shape}, Validation shape: {df_val.shape}")

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

# --- 1. Text Embeddings (SBERT) ---
print("\nGenerating SBERT text embeddings...")
sbert_model = SentenceTransformer(CONFIG['sbert_model'])

# Cache embeddings to save time on future runs
train_emb_path = os.path.join(CONFIG['checkpoint_folder'], 'train_text_embeddings.npy')
val_emb_path = os.path.join(CONFIG['checkpoint_folder'], 'val_text_embeddings.npy')

if os.path.exists(train_emb_path):
    train_text_emb = np.load(train_emb_path)
    print("Loaded cached train embeddings.")
else:
    train_texts = df_train['catalog_content'].fillna('').tolist()
    train_text_emb = sbert_model.encode(train_texts, batch_size=64, show_progress_bar=True)
    np.save(train_emb_path, train_text_emb)
    print("Generated and saved train embeddings.")

if os.path.exists(val_emb_path):
    val_text_emb = np.load(val_emb_path)
    print("Loaded cached validation embeddings.")
else:
    val_texts = df_val['catalog_content'].fillna('').tolist()
    val_text_emb = sbert_model.encode(val_texts, batch_size=64, show_progress_bar=True)
    np.save(val_emb_path, val_text_emb)
    print("Generated and saved validation embeddings.")

# --- 2. Structural Features ---
structural_features = [
    'Normalized_Value', 'Pack_Quantity_Log', 'Brand_BTE'
] + [c for c in df_train.columns if c.startswith('Unit_')]
print(f"\nUsing structural features: {structural_features}")

train_struct = df_train[structural_features].values
val_struct = df_val[structural_features].values

# --- 3. Combine Features & Prepare Target Variable ---
X_train = np.concatenate([train_text_emb, train_struct], axis=1)
X_val = np.concatenate([val_text_emb, val_struct], axis=1)

# Apply log transform to the target variable to stabilize variance
y_train = np.log1p(df_train['price'].values)
y_val = np.log1p(df_val['price'].values)

train_pool = Pool(X_train, y_train)
val_pool = Pool(X_val, y_val)
print(f"\nFinal feature matrix shapes: X_train={X_train.shape}, X_val={X_val.shape}")

# =============================================================================
# MODEL TRAINING
# =============================================================================

# --- SMAPE Metric Definition ---
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error"""
    denominator = (np.abs(y_true) + np.abs(y_pred))
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0 # Handle cases where both true and pred are zero
    return 100 * 2 * np.mean(diff)

# --- Checkpoint Callback Class ---
class CheckpointCallback:
    def __init__(self, interval, checkpoint_folder):
        self.interval = interval
        self.checkpoint_folder = checkpoint_folder
        self.best_smape = float('inf')
        self.best_model_path = None

    def after_iteration(self, info):
        iteration = info.iteration
        if iteration > 0 and iteration % self.interval == 0:
            try:
                # Make predictions and inverse transform
                current_preds_log = info.model.predict(val_pool)
                current_preds = np.expm1(current_preds_log)
                current_preds = np.maximum(current_preds, 0.01) # Floor predictions

                # Calculate SMAPE on original price scale
                actuals = df_val['price'].values
                current_smape = smape(actuals, current_preds)

                # Save checkpoint
                chk_path = os.path.join(self.checkpoint_folder, f"epochs/model_iter_{iteration}.cbm")
                info.model.save_model(chk_path)
                print(f"\n--- Iteration {iteration} | SMAPE: {current_smape:.4f} ---")
                print(f"Saved checkpoint: {chk_path}")

                # Check if this is the best model so far
                if current_smape < self.best_smape:
                    self.best_smape = current_smape
                    self.best_model_path = os.path.join(self.checkpoint_folder, "best_model.cbm")
                    info.model.save_model(self.best_model_path)
                    print(f"*** New best model saved (SMAPE: {self.best_smape:.4f}) ***")
            except Exception as e:
                print(f"Error during checkpoint at iteration {iteration}: {e}")
        return True

# --- Initialize and Train ---
model = CatBoostRegressor(**CONFIG['catboost_params'])
callback = CheckpointCallback(interval=CONFIG['checkpoint_interval'], checkpoint_folder=CONFIG['checkpoint_folder'])

print("\nStarting CatBoost training...")
model.fit(
    train_pool,
    eval_set=val_pool,
    verbose=CONFIG['catboost_params']['verbose'],
    callbacks=[callback]
)

# =============================================================================
# FINAL EVALUATION AND SAVING
# =============================================================================

print("\nTraining complete. Evaluating final model...")

# Use the best model saved by early stopping for final predictions
val_pred_log = model.predict(X_val)
val_pred = np.expm1(val_pred_log)
val_pred = np.maximum(val_pred, 0.01) # Ensure no negative prices

val_actual = df_val['price'].values

# Calculate final metrics
final_smape = smape(val_actual, val_pred)
final_mae = mean_absolute_error(val_actual, val_pred)
final_rmse = np.sqrt(mean_squared_error(val_actual, val_pred))
final_r2 = r2_score(val_actual, val_pred)

metrics = {
    'final_model_validation': {
        'smape': float(final_smape),
        'mae': float(final_mae),
        'rmse': float(final_rmse),
        'r2': float(final_r2)
    },
    'best_model_smape_during_training': float(callback.best_smape),
    'training_end_time': str(datetime.now())
}

with open(os.path.join(CONFIG['checkpoint_folder'], 'final_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=4)

print("\n--- Final Validation Metrics ---")
print(f"SMAPE: {final_smape:.4f}")
print(f"MAE:   {final_mae:.4f}")
print(f"RMSE:  {final_rmse:.4f}")
print(f"R²:    {final_r2:.4f}")
print("--------------------------------")
print(f"Best model saved at: {callback.best_model_path}")
print("Script finished successfully.")