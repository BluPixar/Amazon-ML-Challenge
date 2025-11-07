"""
SBERT + CatBoost Test Inference Pipeline
========================================
Purpose: Load the trained CatBoost model and generate final price predictions
on the unseen test.csv data, ensuring the feature structure exactly matches training.
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from catboost import CatBoostRegressor
from sentence_transformers import SentenceTransformer
import re

# --- 1. CONFIGURATION (Must match training config) ---

CONFIG = {
    'dataset_folder': 'dataset',
    'checkpoint_folder': 'checkpoints/sbert_catboost',
    'output_filename': 'test_out.csv',
}

# --- 2. ASSET AND FEATURE LOADING ---

def load_assets(checkpoint_folder):
    """Loads the trained CatBoost model and SBERT/Feature metadata."""
    
    # Load Model Metadata
    try:
        with open(os.path.join(checkpoint_folder, 'sbert_info.json'), 'r') as f:
            sbert_info = json.load(f)
        with open(os.path.join(checkpoint_folder, 'feature_info.json'), 'r') as f:
            feature_info = json.load(f)
    except FileNotFoundError as e:
        print(f" ERROR: Checkpoint metadata not found in {checkpoint_folder}. Did you run training?")
        raise e
        
    # Load Trained CatBoost Model
    model = CatBoostRegressor()
    model_path = os.path.join(checkpoint_folder, 'best_model.cbm')
    model.load_model(model_path)
    print(f"✓ CatBoost model loaded from: {model_path}")
    
    # Load SBERT Model
    sbert_model = SentenceTransformer(sbert_info['model_name'])
    print(f"✓ SBERT model loaded: {sbert_info['model_name']}")
    
    return model, sbert_model, feature_info

# --- 3. TEST DATA PREPARATION (Matching Training Features) ---

def load_and_prepare_test_data(data_folder, structural_cols):
    """Loads and merges the original test data with the necessary structural features."""
    
    # 1. Load original test data
    df_test_orig = pd.read_csv(os.path.join(data_folder, 'test.csv'), sep=';')
    
    # 2. Load structural features CSV (created by the structural feature script)
    structural_path = os.path.join(data_folder, 'test_complete.csv')
    
    if not os.path.exists(structural_path):
        print(f" FATAL ERROR: Required structural features file not found: {structural_path}")
        print("Please run the feature engineering script on test.csv first.")
        raise FileNotFoundError(f"Missing structural features: {structural_path}")
        
    df_structural = pd.read_csv(structural_path)
    
    # 3. Merge based on sample_id
    df_test = pd.merge(df_test_orig, df_structural, on='sample_id', how='left')
    
    print(f"✓ Loaded and merged test data: {df_test.shape}")
    return df_test

def extract_all_features(df, sbert_model, feature_info):
    """Generates SBERT features and creates placeholder for the missing image features."""
    
    # 1. SBERT Embeddings (Text)
    print("\nGenerating SBERT embeddings for test set...")
    test_texts = df['catalog_content'].fillna('').tolist()
    test_text_embeddings = sbert_model.encode(test_texts, show_progress_bar=False, batch_size=32)
    text_dim = test_text_embeddings.shape[1]
    print(f"✓ Text embeddings shape: {test_text_embeddings.shape}")

    # 2. Structural Features (Loaded from the merged DF)
    structural_cols = feature_info['structural_features']
    X_structural = df[structural_cols].values
    
    # 3. Handle Missing Image Features (CRUCIAL STEP)
    trained_total_dim = feature_info['total_features']
    current_dim = text_dim + X_structural.shape[1]
    
    if current_dim < trained_total_dim:
        missing_dim = trained_total_dim - current_dim
        print(f" WARNING: Missing {missing_dim} dimensions (Assumed ResNet features).")
        print("   Filling with a zero-vector placeholder to match model input size.")
        
        # Create a zero-vector placeholder of the correct size
        zero_placeholder = np.zeros((df.shape[0], missing_dim), dtype=np.float32)
        
        # Concatenate SBERT, Structural, and the Zeros
        X_test = np.concatenate([test_text_embeddings, X_structural, zero_placeholder], axis=1)
    else:
        # If no image features were trained (as assumed by your final training fix),
        # the dimensions should match already.
        X_test = np.concatenate([test_text_embeddings, X_structural], axis=1)

    print(f" Final test feature matrix shape: {X_test.shape}")
    return X_test

# --- 4. MAIN EXECUTION ---

if __name__ == '__main__':
    print("="*70)
    print("STARTING TEST INFERENCE FOR SBERT + CATBOOST")
    print("="*70)
    
    # Step 1: Load Assets (Model and Metadata)
    try:
        model, sbert_model, feature_info = load_assets(CONFIG['checkpoint_folder'])
    except Exception as e:
        print(f"FATAL ERROR during asset loading: {e}")
        exit(1)
    
    # Step 2: Load and Prepare Data
    try:
        df_test = load_and_prepare_test_data(CONFIG['dataset_folder'], feature_info['structural_features'])
    except Exception:
        exit(1) # Error already printed in load_and_prepare_test_data

    # Step 3: Extract Features (SBERT and Structural)
    X_test = extract_all_features(df_test, sbert_model, feature_info)
    
    # Final Sanity Check on feature dimension
    if X_test.shape[1] != feature_info['total_features']:
        print("\n CRITICAL ERROR: Final feature dimension mismatch.")
        print(f"  Trained: {feature_info['total_features']} | Test: {X_test.shape[1]}")
        print("  Inference cannot proceed safely.")
        exit(1)
        
    # Step 4: Generate Predictions
    print("\nGenerating final price predictions...")
    pred_log = model.predict(X_test)
    
    # Convert from log space (np.expm1) and ensure positivity (np.maximum)
    predictions = np.maximum(np.expm1(pred_log), 0.01)
    
    # Step 5: Create Submission File
    output_df = pd.DataFrame({
        'sample_id': df_test['sample_id'].values,
        'price': predictions.round(2) # Round to 2 decimal places for submission
    })
    
    output_path = os.path.join(CONFIG['dataset_folder'], CONFIG['output_filename'])
    output_df.to_csv(output_path, index=False)
    
    print("\n" + "="*70)
    print(" INFERENCE COMPLETE")
    print(f"Final predictions saved to: {output_path}")
    print(f"Total predictions generated: {len(output_df)}")
    print("="*70)