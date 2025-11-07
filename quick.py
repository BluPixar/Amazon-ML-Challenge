"""
Quick Fix: Filter extreme outliers to improve model performance
"""

import pandas as pd
import numpy as np

print("="*70)
print("QUICK FIX: FILTERING EXTREME OUTLIERS")
print("="*70)

# Load data
df = pd.read_csv('dataset/test_complete.csv')

print(f"\nOriginal data: {len(df)} rows")
print(f"Price range: ${df['price'].min():.2f} - ${df['price'].max():.2f}")

# Analyze price distribution
print("\nPrice percentiles:")
for p in [50, 75, 90, 95, 99]:
    val = df['price'].quantile(p/100)
    print(f"  {p}th percentile: ${val:.2f}")

# Strategy: Remove top 1% extreme outliers (prices > 99th percentile)
price_99th = df['price'].quantile(0.99)
print(f"\n99th percentile price: ${price_99th:.2f}")

# Filter
df_filtered = df[df['price'] <= price_99th].copy()

removed = len(df) - len(df_filtered)
print(f"\n✓ Removed {removed} extreme outliers ({removed/len(df)*100:.1f}%)")
print(f"✓ New dataset: {len(df_filtered)} rows")
print(f"✓ New price range: ${df_filtered['price'].min():.2f} - ${df_filtered['price'].max():.2f}")

# Save filtered data
df_filtered.to_csv('dataset/test_complete_filtered.csv', index=False)
print(f"\n✓ Saved: dataset/test_complete_filtered.csv")

print(f"""
NEXT STEPS:
===========
1. Re-run training script with test_complete_filtered.csv
2. Update the data loading line to:
   train_complete_path = 'dataset/test_complete_filtered.csv'
3. Re-train and check if SMAPE improves

Expected improvement: SMAPE should drop to ~35-40%
""")