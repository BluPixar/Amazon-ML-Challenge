"""
Backup current model before retraining
"""

import shutil
from pathlib import Path
from datetime import datetime

print("="*70)
print("BACKING UP CURRENT MODEL")
print("="*70)

# Create backup folders with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_checkpoint_dir = Path(f"checkpoints/sbert_catboost_backup_{timestamp}")
backup_prediction_dir = Path(f"predictions/sbert_catboost_backup_{timestamp}")

# Backup checkpoints
src_checkpoint = Path("checkpoints/sbert_catboost")
if src_checkpoint.exists():
    shutil.copytree(src_checkpoint, backup_checkpoint_dir)
    print(f"\n✓ Backed up checkpoints to: {backup_checkpoint_dir}")
else:
    print(f"\n⚠️  No checkpoints found at: {src_checkpoint}")

# Backup predictions
src_prediction = Path("predictions/sbert_catboost")
if src_prediction.exists():
    shutil.copytree(src_prediction, backup_prediction_dir)
    print(f"✓ Backed up predictions to: {backup_prediction_dir}")
else:
    print(f"⚠️  No predictions found at: {src_prediction}")

print("\n" + "="*70)
print("✅ BACKUP COMPLETE!")
print("="*70)

print(f"""
Your original model is now safely backed up!

📁 Backup Locations:
  • {backup_checkpoint_dir}/
  • {backup_prediction_dir}/

🔄 Now you can safely retrain:
  1. python quick_fix_outliers.py
  2. python sbert_catboost_training.py
  3. python sbert_catboost_inference.py
  4. python validation.py

If you want to restore the old model later, just copy the backup folders back.
""")