"""
PRE-STEPS FOR ENSEMBLE MODEL TRAINING
======================================

This script ensures your SBERT+CatBoost model integrates properly
with your team's ensemble meta-learner.

Key Requirements:
1. Train/Validation split must be IDENTICAL across all 4 models
2. Predictions must align by sample_id
3. Checkpoints must be saveable and loadable
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

print("="*70)
print("PRE-STEP 1: VERIFY DATA CONSISTENCY")
print("="*70)

DATASET_FOLDER = 'dataset'

# Load all versions
train_original = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'))
train_complete = pd.read_csv(os.path.join(DATASET_FOLDER, 'train_complete.csv'))

print(f"\n✓ Original train.csv: {train_original.shape}")
print(f"✓ Complete train.csv: {train_complete.shape}")

# CRITICAL: Verify sample_id order matches
if not train_original['sample_id'].equals(train_complete['sample_id']):
    print("\n⚠️  WARNING: sample_id order doesn't match!")
    print("Sorting both by sample_id...")
    train_original = train_original.sort_values('sample_id').reset_index(drop=True)
    train_complete = train_complete.sort_values('sample_id').reset_index(drop=True)
    
    # Save sorted version
    train_complete.to_csv(os.path.join(DATASET_FOLDER, 'train_complete_sorted.csv'), index=False)
    print("✓ Saved sorted version: train_complete_sorted.csv")
else:
    print("\n✓ sample_id order matches perfectly!")

print("\n" + "="*70)
print("PRE-STEP 2: CREATE STANDARDIZED TRAIN/VAL SPLIT")
print("="*70)

# CRITICAL: All 4 models MUST use same train/val split
# Your lead specified: First 65000 for training, last 10000 for validation

train_indices = list(range(0, 65000))
val_indices = list(range(65000, 75000))

print(f"\n✓ Training rows: {len(train_indices)} (indices 0-64999)")
print(f"✓ Validation rows: {len(val_indices)} (indices 65000-74999)")

# Save these indices for your teammates
split_info = {
    'train_indices': train_indices,
    'val_indices': val_indices,
    'train_sample_ids': train_original.iloc[train_indices]['sample_id'].tolist(),
    'val_sample_ids': train_original.iloc[val_indices]['sample_id'].tolist()
}

import json
with open(os.path.join(DATASET_FOLDER, 'train_val_split.json'), 'w') as f:
    json.dump(split_info, f, indent=2)

print(f"\n✓ Saved split info to: train_val_split.json")
print(f"✓ Share this file with your team so everyone uses SAME split!")

print("\n" + "="*70)
print("PRE-STEP 3: CREATE SAMPLE_ID REFERENCE FILES")
print("="*70)

# For meta-learner to work, all models need to output predictions
# in the SAME order with sample_ids

# Training sample IDs (65000)
train_sample_ids = train_original.iloc[train_indices][['sample_id']].copy()
train_sample_ids.to_csv(os.path.join(DATASET_FOLDER, 'train_sample_ids.csv'), index=False)
print(f"\n✓ Created train_sample_ids.csv (65,000 rows)")

# Validation sample IDs (10000)
val_sample_ids = train_original.iloc[val_indices][['sample_id']].copy()
val_sample_ids.to_csv(os.path.join(DATASET_FOLDER, 'val_sample_ids.csv'), index=False)
print(f"✓ Created val_sample_ids.csv (10,000 rows)")

# Test sample IDs (75000)
test_original = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))
test_sample_ids = test_original[['sample_id']].copy()
test_sample_ids.to_csv(os.path.join(DATASET_FOLDER, 'test_sample_ids.csv'), index=False)
print(f"✓ Created test_sample_ids.csv (75,000 rows)")

print("\n" + "="*70)
print("PRE-STEP 4: PREPARE YOUR MODEL'S DATA SUBSETS")
print("="*70)

# Create your specific train and val subsets
train_subset = train_complete.iloc[train_indices].copy()
val_subset = train_complete.iloc[val_indices].copy()

train_subset.to_csv(os.path.join(DATASET_FOLDER, 'train_complete_65k.csv'), index=False)
val_subset.to_csv(os.path.join(DATASET_FOLDER, 'val_complete_10k.csv'), index=False)

print(f"\n✓ Created train_complete_65k.csv: {train_subset.shape}")
print(f"✓ Created val_complete_10k.csv: {val_subset.shape}")

print("\n" + "="*70)
print("PRE-STEP 5: CHECKPOINT DIRECTORY STRUCTURE")
print("="*70)

# Create standardized checkpoint folders
checkpoint_dirs = [
    'checkpoints',
    'checkpoints/sbert_catboost',
    'checkpoints/sbert_catboost/epochs',
    'predictions',
    'predictions/sbert_catboost'
]

for dir_path in checkpoint_dirs:
    Path(dir_path).mkdir(parents=True, exist_ok=True)
    print(f"✓ Created: {dir_path}/")

print("\n" + "="*70)
print("PRE-STEP 6: PREDICTION OUTPUT FORMAT")
print("="*70)

# Show expected format for meta-learner
print("""
Each model should output 3 prediction files:

1. train_predictions.csv (65,000 rows)
   sample_id, predicted_price
   
2. val_predictions.csv (10,000 rows)
   sample_id, predicted_price
   
3. test_predictions.csv (75,000 rows)
   sample_id, predicted_price

All files MUST:
- Have sample_ids in the SAME order as reference files
- Have positive float predictions
- Match the row counts exactly
""")

# Create template
template = pd.DataFrame({
    'sample_id': [12345, 67890],
    'predicted_price': [10.5, 25.3]
})

template.to_csv(os.path.join('predictions', 'prediction_template.csv'), index=False)
print(f"\n✓ Created prediction_template.csv as reference")

print("\n" + "="*70)
print("PRE-STEP 7: VERIFY IMAGE AVAILABILITY")
print("="*70)

# Check if images are downloaded
image_folder = Path('images/train_images')
if image_folder.exists():
    image_count = len(list(image_folder.glob('*.jpg'))) + len(list(image_folder.glob('*.png')))
    print(f"\n✓ Found {image_count:,} images in images/train_images/")
    
    # Check for grey.jpg fallback
    grey_path = Path('images/grey.jpg')
    if grey_path.exists():
        print(f"✓ Found fallback grey.jpg")
    else:
        print(f"⚠️  WARNING: grey.jpg not found - create 224x224 grey image")
else:
    print(f"\n⚠️  WARNING: images/train_images/ folder not found")
    print(f"   You need to download images before training!")

print("\n" + "="*70)
print("✅ ALL PRE-STEPS COMPLETE!")
print("="*70)

print("""
SUMMARY - Files Created for Ensemble:
=====================================

1. train_val_split.json
   → Share with team - ensures everyone uses SAME split
   
2. train_sample_ids.csv (65k rows)
   → Training sample IDs in order
   
3. val_sample_ids.csv (10k rows)
   → Validation sample IDs in order
   
4. test_sample_ids.csv (75k rows)
   → Test sample IDs in order
   
5. train_complete_65k.csv
   → Your training data (with engineered features)
   
6. val_complete_10k.csv
   → Your validation data (with engineered features)
   
7. Checkpoint folders ready
   → checkpoints/sbert_catboost/
   
8. Prediction folders ready
   → predictions/sbert_catboost/

NEXT STEPS:
===========
1. Share train_val_split.json with your team
2. Download all images if not done
3. Train your SBERT+CatBoost model
4. Save predictions in standardized format
5. Your lead will combine all 4 models' predictions in meta-learner

CRITICAL REMINDERS:
==================
✓ All 4 models MUST use indices 0-64999 for training
✓ All 4 models MUST use indices 65000-74999 for validation
✓ All predictions MUST include sample_id
✓ All predictions MUST be positive floats
✓ Checkpoints MUST be loadable for meta-learner

Ready to train! 🚀
""")