"""
STEP 8 — TRAIN THE MODEL
=====================================================================
What this script does:
  - Downloads pretrained YOLOv8s model (first time only)
  - Trains it on your traffic sign dataset
  - Saves the best model to: runs/train/traffic_signs/weights/best.pt

This step takes time:
  - With GPU : 20–60 minutes for 50 epochs
  - With CPU : 2–6 hours for 50 epochs (be patient!)

Run from inside traffic_sign_project folder:
  python scripts/STEP8_train.py
=====================================================================
"""

import os
import torch
from ultralytics import YOLO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAML_PATH    = os.path.join(PROJECT_ROOT, "data.yaml")
RUNS_DIR     = os.path.join(PROJECT_ROOT, "runs")

# ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("  STEP 8 — TRAINING THE MODEL")
print("=" * 60)

# ─── 1. Check data.yaml exists ───
if not os.path.exists(YAML_PATH):
    print(f"\n  ❌ ERROR: data.yaml not found!")
    print("     Run STEP7_create_yaml.py first!")
    exit()

# ─── 2. Detect hardware ───
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\n  Hardware check:")
print(f"  Device    : {device.upper()}")

if device == 'cuda':
    print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM      : {torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")
    BATCH_SIZE = 16   # Works for most GPUs with 4GB+ VRAM
else:
    print(f"  ⚠️  No GPU found — training on CPU will be SLOW")
    print(f"     Consider using Google Colab (free GPU) if this is too slow")
    BATCH_SIZE = 4    # Smaller batch for CPU

# ─── 3. Model choice explanation ───
print(f"""
  Model: YOLOv8s (small)
  ─────────────────────
  This is pretrained on 80 object types (COCO dataset).
  We will "fine-tune" it to detect traffic signs.
  
  Think of it like a student who already knows basic object
  recognition — we're just teaching them traffic signs.

  Training settings:
    Epochs     : 50   (full passes through your dataset)
    Batch size : {BATCH_SIZE}   (images processed at once)
    Image size : 640  (pixels, square)
    Optimizer  : Adam
""")

input("  Press ENTER to start training... (Ctrl+C to cancel)")

# ─── 4. Load pretrained model ───
print("\n  ⬇️  Loading pretrained YOLOv8s model...")
print("     (First time: downloads ~22MB from internet)")
model = YOLO('yolov8s.pt')
print("  ✅ Model loaded!\n")

# ─── 5. Train ───
print("  🚀 Starting training...")
print("  " + "─" * 55)
print("  What you will see:")
print("    Epoch = current round of training")
print("    box_loss ↓ = bounding box error (lower is better)")
print("    cls_loss ↓ = classification error (lower is better)")
print("    mAP50 ↑   = accuracy score (higher is better)")
print("  " + "─" * 55 + "\n")

results = model.train(
    data       = YAML_PATH,
    epochs     = 50,          # Increase to 100 if mAP keeps improving at epoch 50
    imgsz      = 640,
    batch      = BATCH_SIZE,
    optimizer  = 'Adam',
    lr0        = 0.001,       # Starting learning rate
    lrf        = 0.01,        # Final learning rate (lr0 × lrf)
    weight_decay = 0.0005,
    
    # Built-in augmentation (makes model stronger with small datasets)
    hsv_h      = 0.015,
    hsv_s      = 0.7,
    hsv_v      = 0.4,
    degrees    = 10.0,
    flipud     = 0.0,         # No vertical flip (signs aren't upside down)
    fliplr     = 0.5,
    mosaic     = 1.0,         # Combines 4 images — great for small datasets
    
    # Output settings
    project    = RUNS_DIR,
    name       = 'traffic_signs',
    exist_ok   = True,        # Overwrite previous run with same name
    
    device     = device,
    patience   = 15,          # Stop early if no improvement for 15 epochs
    save       = True,
    verbose    = True
)

# ─── 6. Done ───
best_model = os.path.join(RUNS_DIR, "traffic_signs", "weights", "best.pt")

print("\n" + "=" * 60)
print("  🎉 TRAINING COMPLETE!")
print("=" * 60)
print(f"\n  Results saved to : {os.path.join(RUNS_DIR, 'traffic_signs')}/")
print(f"  Best model saved : {best_model}")
print()
print("  Files in results folder:")
print("    weights/best.pt   ← Best model (use this for testing)")
print("    weights/last.pt   ← Model from last epoch")
print("    results.csv       ← Training numbers (loss, mAP per epoch)")
print("    results.png       ← Training graph image")
print("    confusion_matrix.png ← Which classes get confused")
print()

if os.path.exists(best_model):
    print(f"  ✅ best.pt confirmed at: {best_model}")
else:
    print("  ⚠️  best.pt not found — training may have failed")
    print("     Check the output above for errors")

print()
print("  NEXT STEP →  python scripts/STEP9_evaluate.py")
print("=" * 60)
