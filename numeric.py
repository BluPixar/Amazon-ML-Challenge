import pandas as pd
import numpy as np
import os

print("="*70)
print("CONVERT TRUE/FALSE TO 1/0 IN FEATURE FILES")
print("="*70)

DATASET_FOLDER = 'dataset'

# === STEP 1: Process TRAIN features ===
print("\n[STEP 1] Processing TRAIN features...")
print("-"*70)

train_input = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')
train_output = os.path.join(DATASET_FOLDER, 'test_features_numeric.csv')

try:
    df_train = pd.read_csv(train_input)
    print(f"  ✓ Loaded: {train_input}")
    print(f"  ✓ Shape: {df_train.shape}")
    print(f"  ✓ Columns: {len(df_train.columns)}")
    
    # Show data types before conversion
    bool_cols_before = df_train.select_dtypes(include=['bool']).columns.tolist()
    print(f"  ✓ Found {len(bool_cols_before)} boolean columns")
    
    # Convert all boolean columns to int (True -> 1, False -> 0)
    for col in df_train.columns:
        if df_train[col].dtype == 'bool':
            df_train[col] = df_train[col].astype(int)
            print(f"    - Converted '{col}': bool -> int")
    
    # Also handle string 'True'/'False' if any exist
    for col in df_train.columns:
        if df_train[col].dtype == 'object':
            if df_train[col].isin(['True', 'False', 'TRUE', 'FALSE']).any():
                df_train[col] = df_train[col].map({'True': 1, 'TRUE': 1, 'False': 0, 'FALSE': 0})
                print(f"    - Converted '{col}': string bool -> int")
    
    # Save the converted file
    df_train.to_csv(train_output, index=False)
    
    file_size = os.path.getsize(train_output) / (1024*1024)
    print(f"\n  ✅ Saved: {train_output}")
    print(f"  ✅ Size: {file_size:.2f} MB")
    print(f"  ✅ Rows: {len(df_train):,}, Columns: {len(df_train.columns)}")
    
    # Verify no boolean columns remain
    bool_cols_after = df_train.select_dtypes(include=['bool']).columns.tolist()
    if len(bool_cols_after) == 0:
        print(f"  ✅ All boolean columns converted to numeric!")
    else:
        print(f"  ⚠️  Warning: {len(bool_cols_after)} boolean columns still remain")
    
except FileNotFoundError:
    print(f"  ❌ ERROR: File not found - {train_input}")
    exit(1)
except Exception as e:
    print(f"  ❌ ERROR: {e}")
    exit(1)

# === STEP 2: Process TEST features ===
print("\n[STEP 2] Processing TEST features...")
print("-"*70)

test_input = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')
test_output = os.path.join(DATASET_FOLDER, 'test_features_numeric.csv')

try:
    df_test = pd.read_csv(test_input)
    print(f"  ✓ Loaded: {test_input}")
    print(f"  ✓ Shape: {df_test.shape}")
    print(f"  ✓ Columns: {len(df_test.columns)}")
    
    # Show data types before conversion
    bool_cols_before = df_test.select_dtypes(include=['bool']).columns.tolist()
    print(f"  ✓ Found {len(bool_cols_before)} boolean columns")
    
    # Convert all boolean columns to int (True -> 1, False -> 0)
    for col in df_test.columns:
        if df_test[col].dtype == 'bool':
            df_test[col] = df_test[col].astype(int)
            print(f"    - Converted '{col}': bool -> int")
    
    # Also handle string 'True'/'False' if any exist
    for col in df_test.columns:
        if df_test[col].dtype == 'object':
            if df_test[col].isin(['True', 'False', 'TRUE', 'FALSE']).any():
                df_test[col] = df_test[col].map({'True': 1, 'TRUE': 1, 'False': 0, 'FALSE': 0})
                print(f"    - Converted '{col}': string bool -> int")
    
    # Save the converted file
    df_test.to_csv(test_output, index=False)
    
    file_size = os.path.getsize(test_output) / (1024*1024)
    print(f"\n  ✅ Saved: {test_output}")
    print(f"  ✅ Size: {file_size:.2f} MB")
    print(f"  ✅ Rows: {len(df_test):,}, Columns: {len(df_test.columns)}")
    
    # Verify no boolean columns remain
    bool_cols_after = df_test.select_dtypes(include=['bool']).columns.tolist()
    if len(bool_cols_after) == 0:
        print(f"  ✅ All boolean columns converted to numeric!")
    else:
        print(f"  ⚠️  Warning: {len(bool_cols_after)} boolean columns still remain")
    
except FileNotFoundError:
    print(f"  ❌ ERROR: File not found - {test_input}")
except Exception as e:
    print(f"  ❌ ERROR: {e}")

# === STEP 3: Show comparison ===
print("\n" + "="*70)
print("COMPARISON - BEFORE vs AFTER")
print("="*70)

print("\n📊 TRAIN Data Sample (First 3 rows):")
print("-"*70)
print("NUMERIC VERSION:")
print(df_train.head(3).to_string())

print("\n\n📊 TEST Data Sample (First 3 rows):")
print("-"*70)
print("NUMERIC VERSION:")
print(df_test.head(3).to_string())

# === STEP 4: Summary ===
print("\n" + "="*70)
print("✅ CONVERSION COMPLETE!")
print("="*70)

print(f"""
NEW FILES CREATED:
  1. {train_output}
     - Rows: {len(df_train):,}
     - Columns: {len(df_train.columns)}
     - All TRUE/FALSE converted to 1/0
     
  2. {test_output}
     - Rows: {len(df_test):,}
     - Columns: {len(df_test.columns)}
     - All TRUE/FALSE converted to 1/0

ORIGINAL FILES:
  - train_structural_features.csv (preserved)
  - test_structural_features.csv (preserved)

🎯 USE THESE NEW FILES FOR MODEL TRAINING!
""")

# === STEP 5: Verify data types ===
print("="*70)
print("DATA TYPES VERIFICATION")
print("="*70)

print("\nTRAIN Data Types:")
print(df_train.dtypes.value_counts())

print("\nTEST Data Types:")
print(df_test.dtypes.value_counts())

print("\n✅ All boolean columns should now be int64 or float64!")