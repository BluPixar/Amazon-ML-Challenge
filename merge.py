import pandas as pd
import os

print("="*70)
print("MERGE ORIGINAL DATA WITH ENGINEERED FEATURES")
print("="*70)

DATASET_FOLDER = 'dataset'

# === STEP 1: Merge TRAIN data ===
print("\n[STEP 1] Merging TRAIN data...")
print("-"*70)

# Load original train
train_orig = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'))
print(f"  ✓ Loaded train.csv: {train_orig.shape}")
print(f"  ✓ Columns: {train_orig.columns.tolist()}")

# Load engineered features
train_features = pd.read_csv(os.path.join(DATASET_FOLDER, 'train_features_numeric.csv'))
print(f"  ✓ Loaded train_features_numeric.csv: {train_features.shape}")
print(f"  ✓ Columns: {train_features.columns.tolist()}")

# Merge on sample_id
train_merged = pd.merge(
    train_orig,
    train_features,
    on='sample_id',
    how='inner'
)

print(f"\n  ✓ Merged shape: {train_merged.shape}")
print(f"  ✓ Total columns: {len(train_merged.columns)}")

# Show what we have
print(f"\n  Column breakdown:")
print(f"    - sample_id")
print(f"    - catalog_content (original text)")
print(f"    - image_link (original URL)")
print(f"    - price (original target)")
print(f"    - {len(train_features.columns)-1} engineered features")

# Save merged file
train_output = os.path.join(DATASET_FOLDER, 'train_complete.csv')
train_merged.to_csv(train_output, index=False)

file_size = os.path.getsize(train_output) / (1024*1024)
print(f"\n  ✅ Saved: {train_output}")
print(f"  ✅ Size: {file_size:.2f} MB")
print(f"  ✅ Rows: {len(train_merged):,}, Columns: {len(train_merged.columns)}")

# === STEP 2: Merge TEST data ===
print("\n[STEP 2] Merging TEST data...")
print("-"*70)

# Load original test
test_orig = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))
print(f"  ✓ Loaded test.csv: {test_orig.shape}")
print(f"  ✓ Columns: {test_orig.columns.tolist()}")

# Load engineered features
test_features = pd.read_csv(os.path.join(DATASET_FOLDER, 'test_features_numeric.csv'))
print(f"  ✓ Loaded test_features_numeric.csv: {test_features.shape}")
print(f"  ✓ Columns: {test_features.columns.tolist()}")

# Merge on sample_id
test_merged = pd.merge(
    test_orig,
    test_features,
    on='sample_id',
    how='inner'
)

print(f"\n  ✓ Merged shape: {test_merged.shape}")
print(f"  ✓ Total columns: {len(test_merged.columns)}")

# Show what we have
print(f"\n  Column breakdown:")
print(f"    - sample_id")
print(f"    - catalog_content (original text)")
print(f"    - image_link (original URL)")
print(f"    - {len(test_features.columns)-1} engineered features")

# Save merged file
test_output = os.path.join(DATASET_FOLDER, 'test_complete.csv')
test_merged.to_csv(test_output, index=False)

file_size = os.path.getsize(test_output) / (1024*1024)
print(f"\n  ✅ Saved: {test_output}")
print(f"  ✅ Size: {file_size:.2f} MB")
print(f"  ✅ Rows: {len(test_merged):,}, Columns: {len(test_merged.columns)}")

# === STEP 3: Show sample ===
print("\n" + "="*70)
print("SAMPLE OF MERGED DATA")
print("="*70)

print("\n📊 TRAIN (first 2 rows, selected columns):")
print("-"*70)
sample_cols = ['sample_id', 'price', 'Normalized_Value', 'Brand_BTE', 'Pack_Quantity_Log']
print(train_merged[sample_cols].head(2).to_string())

print("\n📊 TEST (first 2 rows, selected columns):")
print("-"*70)
sample_cols_test = ['sample_id', 'Normalized_Value', 'Brand_BTE', 'Pack_Quantity_Log']
print(test_merged[sample_cols_test].head(2).to_string())

# === STEP 4: Summary ===
print("\n" + "="*70)
print("✅ MERGE COMPLETE!")
print("="*70)

print(f"""
NEW COMPLETE FILES CREATED:

1. train_complete.csv ({file_size:.2f} MB)
   ✓ Contains: Original columns + All engineered features
   ✓ Columns: {len(train_merged.columns)}
   ✓ Rows: {len(train_merged):,}

2. test_complete.csv ({file_size:.2f} MB)
   ✓ Contains: Original columns + All engineered features
   ✓ Columns: {len(test_merged.columns)}
   ✓ Rows: {len(test_merged):,}

📋 WHAT'S IN THESE FILES:
   - sample_id (identifier)
   - catalog_content (original text - for reference/NLP if needed)
   - image_link (original URL - for reference/vision models if needed)
   - price (train only - original target)
   - All engineered structural features
   - target_log_price (train only - transformed target)
""")

# === STEP 5: Usage recommendations ===
print("="*70)
print("💡 RECOMMENDATIONS FOR MODEL TRAINING")
print("="*70)

print("""
OPTION 1: Use ONLY engineered features (recommended for now)
  ✓ Use: train_features_numeric.csv & test_features_numeric.csv
  ✓ Faster training
  ✓ Less complexity
  
OPTION 2: Use engineered + text features (advanced)
  ✓ Use: train_complete.csv & test_complete.csv
  ✓ Extract text features from 'catalog_content' (TF-IDF, embeddings)
  ✓ Can improve accuracy but more complex
  
OPTION 3: Use engineered + vision features (advanced)
  ✓ Use: train_complete.csv & test_complete.csv
  ✓ Download images from 'image_link' URLs
  ✓ Extract image features using CNN/Vision models
  ✓ Highest potential but most complex

For your first model, START WITH OPTION 1!
You already have good structural features. 🎯
""")

print("\n" + "="*70)
print("Files are ready! Choose your approach and start training! 🚀")
print("="*70)