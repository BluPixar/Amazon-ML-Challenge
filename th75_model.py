"""
Final SBERT + CatBoost Model Training
======================================
Trains the best performing model configuration on the ENTIRE 75,000 row dataset.
This model is intended for the final test set prediction.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
from datetime import datetime
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRegressor, Pool

print("="*70)
print("FINAL MODEL TRAINING (ON ALL 75,000 ROWS)")
print("="*70)

# ============================================================================
# CONFIGURATION FOR THE FINAL MODEL
# ============================================================================

CONFIG = {
    'dataset_folder': 'dataset',
    # --- New, dedicated directories for the final model ---
    'checkpoint_folder': 'checkpoints/sbert_catboost_final_model',

    'sbert_model': 'all-MiniLM-L6-v2',

    # --- Best hyperparameters from your experiments ---
    'catboost_params': {
        'iterations': 8000,
        'learning_rate': 0.03,
        'depth': 6,
        'l2_leaf_reg': 7,
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',
        'loss_function': 'RMSE',
        # No eval_metric or early_stopping_rounds needed when training on full data
    }
}

# Create directories
Path(CONFIG['checkpoint_folder']).mkdir(parents=True, exist_ok=True)

# Save config for this final run
with open(os.path.join(CONFIG['checkpoint_folder'], 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f"\nConfiguration saved.")
print(f"Final model will be saved to: {CONFIG['checkpoint_folder']}")

# ============================================================================
# STEP 1: LOAD THE ENTIRE DATASET
# ============================================================================

print("\n" + "="*70)
print("STEP 1: LOADING ALL 75,000 ROWS FOR TRAINING")
print("="*70)

data_path = os.path.join(CONFIG['dataset_folder'], 'train_complete_filtered.csv')
df_train_full = pd.read_csv(data_path)

print(f"Full training set shape: {df_train_full.shape}")

# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*70)
print("STEP 2: GENERATING FEATURES FOR FULL DATASET")
print("="*70)

sbert_model = SentenceTransformer(CONFIG['sbert_model'])
print("Generating text embeddings...")
train_texts = df_train_full['catalog_content'].fillna('').tolist()
train_text_emb = sbert_model.encode(train_texts, show_progress_bar=True, batch_size=32)

structural_features = ['Normalized_Value', 'Pack_Quantity_Log', 'Brand_BTE'] + [c for c in df_train_full.columns if c.startswith('Unit_')]
train_struct = df_train_full[structural_features].values

X_train_full = np.concatenate([train_text_emb, train_struct], axis=1)
y_train_full = np.log1p(df_train_full['price'].values)

print(f"Final training matrix shape: {X_train_full.shape}")

# Save feature info for the inference script
with open(os.path.join(CONFIG['checkpoint_folder'], 'feature_info.json'), 'w') as f:
    json.dump({'structural_features': structural_features}, f, indent=2)

# ============================================================================
# STEP 3: TRAIN FINAL MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 3: TRAINING THE FINAL MODEL")
print("="*70)

train_pool = Pool(X_train_full, y_train_full)
model = CatBoostRegressor(**CONFIG['catboost_params'])

print("Starting final training run...")
model.fit(train_pool, verbose=100) # No eval_set is used

print("\nTraining complete!")

# ============================================================================
# STEP 4: SAVE THE FINAL MODEL
# ============================================================================

print("\n" + "="*70)
print("STEP 4: SAVING FINAL MODEL")
print("="*70)

final_model_path = os.path.join(CONFIG['checkpoint_folder'], 'final_model.cbm')
model.save_model(final_model_path)
print(f"\nFinal model saved to: {final_model_path}")

print("\n✅ Final model is trained and ready for inference.")