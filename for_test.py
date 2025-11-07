import pandas as pd
import numpy as np
import re
import pickle
import os

# --- Domain Knowledge Constants ---
UNIT_CONVERSION_FACTORS = {
    'ounce': 1.0,
    'oz': 1.0,
    'fl oz': 1.04,
    'pound': 16.0,
    'lb': 16.0,
    'count': 1.0,
    'ct': 1.0,
    'grams': 0.035274,
    'g': 0.035274
}

# --- Feature Extraction ---
def extract_structural_features(df):
    """Extracts Value, Unit, Brand, and Pack Quantity using Regex."""
    df_copy = df.copy()

    df_copy['Value'] = df_copy['catalog_content'].str.extract(r'Value:\s*(\d+\.?\d*)', flags=re.IGNORECASE)[0].astype(float)
    df_copy['Unit_Raw'] = df_copy['catalog_content'].str.extract(r'Unit:\s*(\w+)', flags=re.IGNORECASE)[0].str.lower()
    
    df_copy['Value'] = df_copy['Value'].fillna(1.0)
    df_copy['Unit_Raw'] = df_copy['Unit_Raw'].fillna('unit')
    
    def normalize_unit(row):
        unit = row['Unit_Raw']
        conversion_factor = UNIT_CONVERSION_FACTORS.get(unit, 1.0) 
        return row['Value'] * conversion_factor
    
    df_copy['Normalized_Value'] = df_copy.apply(normalize_unit, axis=1)
    
    brand_match = df_copy['catalog_content'].str.extract(r'Item Name:\s*([A-Z][a-zA-Z\s\&\.\-]+)', flags=re.IGNORECASE)[0]
    df_copy['Brand'] = brand_match.str.strip().str.split(' ').str[0:2].str.join(' ').fillna('Unknown')
    
    pack_match = df_copy['catalog_content'].str.extract(r'(?:Pack of|PK-|PK)\s*(\d+)|(\d+)\s*Count', flags=re.IGNORECASE)
    df_copy['Pack_Quantity'] = pack_match.iloc[:, 0].fillna(pack_match.iloc[:, 1]).fillna(1).astype(int)
    
    return df_copy


print("="*70)
print("PROCESS TEST.CSV ONLY - FEATURE ENGINEERING")
print("="*70)

DATASET_FOLDER = 'dataset'

# === STEP 1: Load existing TRAIN features to extract encoder info ===
print("\n[STEP 1] Loading existing TRAIN features to extract encoding info...")
print("-"*70)

train_features_path = os.path.join(DATASET_FOLDER, 'train_structural_features.csv')

if not os.path.exists(train_features_path):
    print(f"  ❌ ERROR: {train_features_path} not found!")
    print(f"  ❌ You need to run train feature engineering first!")
    exit(1)

df_train_features = pd.read_csv(train_features_path)
print(f"  ✓ Loaded train features: {df_train_features.shape}")
print(f"  ✓ Train columns: {df_train_features.columns.tolist()}")

# Extract the Unit columns (for one-hot encoding consistency)
train_unit_cols = [col for col in df_train_features.columns if col.startswith('Unit_')]
print(f"  ✓ Found {len(train_unit_cols)} unit columns in train data")
print(f"  ✓ Unit columns: {train_unit_cols}")

# Get Brand_BTE global mean (for unseen brands)
brand_bte_mean = df_train_features['Brand_BTE'].mean()
print(f"  ✓ Brand_BTE global mean: {brand_bte_mean:.6f}")

# === STEP 2: Create Brand mapping from train data ===
print("\n[STEP 2] Reconstructing Brand encoder from train data...")
print("-"*70)

# Load original train.csv to get Brand <-> Brand_BTE mapping
df_train_orig = None
for sep in [',', ';', '\t']:
    try:
        df_train_orig = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'), sep=sep)
        if 'price' in df_train_orig.columns:
            print(f"  ✓ Loaded original train.csv")
            break
    except:
        continue

if df_train_orig is None:
    print(f"  ❌ ERROR: Could not load train.csv to extract brand mappings!")
    exit(1)

# Extract brands from original train data
df_train_with_brands = extract_structural_features(df_train_orig)

# Merge with train_features to get Brand -> Brand_BTE mapping
brand_mapping = {}
for idx in range(len(df_train_with_brands)):
    brand = df_train_with_brands.iloc[idx]['Brand']
    bte_value = df_train_features.iloc[idx]['Brand_BTE']
    if brand not in brand_mapping:
        brand_mapping[brand] = bte_value

print(f"  ✓ Created brand mapping with {len(brand_mapping)} unique brands")

# === STEP 3: Load TEST data ===
print("\n[STEP 3] Loading TEST data...")
print("-"*70)

df_test = None
for sep in [',', ';', '\t']:
    try:
        df_test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'), sep=sep)
        if df_test.shape[1] >= 3:
            print(f"  ✓ Loaded test.csv with separator: '{sep}'")
            print(f"  ✓ Shape: {df_test.shape}")
            print(f"  ✓ Columns: {df_test.columns.tolist()}")
            break
    except:
        continue

if df_test is None:
    print("  ❌ ERROR: Could not load test.csv")
    exit(1)

# Remove price if it exists
if 'price' in df_test.columns:
    print(f"  ⚠️  Removing 'price' column from test data")
    df_test = df_test.drop(columns=['price'])

# === STEP 4: Engineer TEST features ===
print("\n[STEP 4] Engineering TEST features...")
print("-"*70)
print(f"  Processing {len(df_test):,} rows...")

# Extract structural features
df_test_features = extract_structural_features(df_test)

# Apply Brand_BTE encoding using the mapping from train
df_test_features['Brand_BTE'] = df_test_features['Brand'].map(brand_mapping).fillna(brand_bte_mean)

unseen_brands = df_test_features['Brand_BTE'].isna().sum()
if unseen_brands > 0:
    print(f"  ⚠️  Found {unseen_brands} rows with unseen brands - filled with global mean")

# Pack Quantity Log
df_test_features['Pack_Quantity_Log'] = np.log1p(df_test_features['Pack_Quantity'])

# One-Hot Encode Units (match train columns exactly!)
# Get unique units from train columns
train_units = [col.replace('Unit_', '') for col in train_unit_cols if col != 'Unit_other']

df_test_features['Unit_Category_OHE'] = df_test_features['Unit_Raw'].apply(
    lambda x: x if x in train_units else 'other'
)

unit_ohe = pd.get_dummies(df_test_features['Unit_Category_OHE'], prefix='Unit')
df_test_features = pd.concat([df_test_features, unit_ohe], axis=1)

# Add missing unit columns (ensure exact match with train)
for col in train_unit_cols:
    if col not in df_test_features.columns:
        df_test_features[col] = False
        print(f"  ⚠️  Added missing column: {col}")

# Select final columns (MUST MATCH TRAIN except target columns)
final_cols = [
    'sample_id',
    'Normalized_Value',
    'Pack_Quantity_Log',
    'Brand_BTE',
] + train_unit_cols  # Use exact unit columns from train

df_test_final = df_test_features[final_cols]

print(f"  ✓ Generated {len(df_test_final.columns)} features")
print(f"  ✓ Feature names: {df_test_final.columns.tolist()}")

# === STEP 5: Verify feature alignment ===
print("\n[STEP 5] Verifying feature alignment with TRAIN...")
print("-"*70)

train_feature_cols = [col for col in df_train_features.columns 
                      if col not in ['target_log_price', 'Log_PPU_Ratio']]
test_feature_cols = df_test_final.columns.tolist()

print(f"  Train features (excluding target): {len(train_feature_cols)}")
print(f"  Test features: {len(test_feature_cols)}")

missing_in_test = set(train_feature_cols) - set(test_feature_cols)
extra_in_test = set(test_feature_cols) - set(train_feature_cols)

if missing_in_test:
    print(f"  ⚠️  WARNING: Features in train but missing in test: {missing_in_test}")
if extra_in_test:
    print(f"  ⚠️  WARNING: Extra features in test: {extra_in_test}")

if not missing_in_test and not extra_in_test:
    print(f"  ✅ PERFECT MATCH! Train and test have identical features")

# === STEP 6: Save TEST features ===
print("\n[STEP 6] Saving TEST features...")
print("-"*70)

test_output = os.path.join(DATASET_FOLDER, 'test_structural_features.csv')
df_test_final.to_csv(test_output, index=False)

file_size = os.path.getsize(test_output) / (1024*1024)
print(f"  ✅ Saved: {test_output}")
print(f"  ✅ Size: {file_size:.2f} MB")
print(f"  ✅ Rows: {len(df_test_final):,}, Columns: {len(df_test_final.columns)}")

# === STEP 7: Show preview ===
print("\n[STEP 7] Preview of TEST features...")
print("-"*70)
print(df_test_final.head(5).to_string())

print("\n" + "="*70)
print("✅ TEST FEATURE ENGINEERING COMPLETE!")
print("="*70)
print("""
✓ Test features have been created
✓ Features match training data (except target columns)
✓ Ready for model predictions!

Column Differences (Expected):
  - Test does NOT have: 'target_log_price' (that's what you predict!)
  - Test does NOT have: 'Log_PPU_Ratio' (needs price to calculate)
""")