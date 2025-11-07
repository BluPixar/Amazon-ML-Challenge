import pandas as pd
import numpy as np
import os

print("="*70)
print("FIXING MISSING Brand_BTE VALUES IN STRUCTURAL FEATURES")
print("="*70)

DATASET_FOLDER = 'dataset'

# === STEP 1: Fix TRAIN features ===
print("\n[1/2] Processing TRAIN features...")
train_path = os.path.join(DATASET_FOLDER, 'train_structural_features.csv')

try:
    df_train = pd.read_csv(train_path)
    print(f"    Loaded: {len(df_train):,} rows, {len(df_train.columns)} columns")
    
    # Check Brand_BTE column
    if 'Brand_BTE' not in df_train.columns:
        print(f"    ERROR: 'Brand_BTE' column not found!")
        print(f"    Available columns: {df_train.columns.tolist()}")
    else:
        missing_before = df_train['Brand_BTE'].isna().sum()
        print(f"    Missing values found: {missing_before:,} ({missing_before/len(df_train)*100:.2f}%)")
        
        if missing_before > 0:
            # Calculate global mean from non-missing values
            global_mean = df_train['Brand_BTE'].mean()
            print(f"    Global mean (from non-missing): {global_mean:.6f}")
            
            # Fill missing values
            df_train['Brand_BTE'] = df_train['Brand_BTE'].fillna(global_mean)
            
            # Verify
            missing_after = df_train['Brand_BTE'].isna().sum()
            print(f"    ✓ Filled {missing_before:,} missing values")
            print(f"    ✓ Remaining missing: {missing_after}")
            
            # Save
            df_train.to_csv(train_path, index=False)
            print(f"    ✓ Saved to: {train_path}")
        else:
            print(f"    ✓ No missing values - file is already clean!")
            global_mean = df_train['Brand_BTE'].mean()
            
except FileNotFoundError:
    print(f"    ERROR: File not found at {train_path}")
    exit(1)
except Exception as e:
    print(f"    ERROR: {e}")
    exit(1)

# === STEP 2: Fix TEST features ===
print("\n[2/2] Processing TEST features...")
test_path = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')

try:
    df_test = pd.read_csv(test_path)
    print(f"    Loaded: {len(df_test):,} rows, {len(df_test.columns)} columns")
    
    if 'Brand_BTE' not in df_test.columns:
        print(f"    ERROR: 'Brand_BTE' column not found!")
        print(f"    Available columns: {df_test.columns.tolist()}")
    else:
        missing_before = df_test['Brand_BTE'].isna().sum()
        print(f"    Missing values found: {missing_before:,} ({missing_before/len(df_test)*100:.2f}%)")
        
        if missing_before > 0:
            # Use global mean from training data
            df_test['Brand_BTE'] = df_test['Brand_BTE'].fillna(global_mean)
            
            missing_after = df_test['Brand_BTE'].isna().sum()
            print(f"    ✓ Filled {missing_before:,} missing values with train global mean")
            print(f"    ✓ Remaining missing: {missing_after}")
            
            # Save
            df_test.to_csv(test_path, index=False)
            print(f"    ✓ Saved to: {test_path}")
        else:
            print(f"    ✓ No missing values - file is already clean!")
            
except FileNotFoundError:
    print(f"    WARNING: Test file not found at {test_path}")
except Exception as e:
    print(f"    ERROR: {e}")

# === STEP 3: Show Summary ===
print("\n" + "="*70)
print("✅ COMPLETE! Summary of Brand_BTE column:")
print("="*70)

print(f"\nTRAIN Features:")
print(f"  Rows: {len(df_train):,}")
print(f"  Brand_BTE - Min: {df_train['Brand_BTE'].min():.4f}")
print(f"  Brand_BTE - Max: {df_train['Brand_BTE'].max():.4f}")
print(f"  Brand_BTE - Mean: {df_train['Brand_BTE'].mean():.4f}")
print(f"  Brand_BTE - Std: {df_train['Brand_BTE'].std():.4f}")
print(f"  Missing values: {df_train['Brand_BTE'].isna().sum()}")

if 'df_test' in locals() and df_test is not None:
    print(f"\nTEST Features:")
    print(f"  Rows: {len(df_test):,}")
    print(f"  Brand_BTE - Min: {df_test['Brand_BTE'].min():.4f}")
    print(f"  Brand_BTE - Max: {df_test['Brand_BTE'].max():.4f}")
    print(f"  Brand_BTE - Mean: {df_test['Brand_BTE'].mean():.4f}")
    print(f"  Brand_BTE - Std: {df_test['Brand_BTE'].std():.4f}")
    print(f"  Missing values: {df_test['Brand_BTE'].isna().sum()}")

print("\n✅ All files have been updated and saved!")
print("="*70)