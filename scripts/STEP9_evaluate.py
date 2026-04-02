"""
STEP 9 — EVALUATE THE MODEL
=====================================================================
What this script does:
  - Loads your trained model (best.pt)
  - Tests it on the test images (images it has NEVER seen)
  - Shows accuracy, precision, recall, F1-score
  - Shows a confusion matrix image

Run from inside traffic_sign_project folder:
  python scripts/STEP9_evaluate.py
=====================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from ultralytics import YOLO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "runs", "traffic_signs", "weights", "best.pt")
YAML_PATH    = os.path.join(PROJECT_ROOT, "data.yaml")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "output_results")

CLASS_NAMES = [
    'bump_ahead',          # 0
    'gap_in_median',       # 1
    'go_slow',             # 2
    'narrow_bridge',       # 3
    'no_entry',            # 4
    'no_overtaking',       # 5
    'no_right_turn',       # 6
    'no_u_turn',           # 7
    'one_way',             # 8
    'pedestrian_crossing', # 9
    'petrol_pump_ahead',   # 10
    'roundabout',          # 11
    'side_road_left',      # 12
    'speed_limit',         # 13
    'traffic_light',       # 14
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  STEP 9 — EVALUATING THE MODEL")
print("=" * 60)

# ─── Check model exists ───
if not os.path.exists(MODEL_PATH):
    print(f"\n  ❌ ERROR: Trained model not found at:")
    print(f"     {MODEL_PATH}")
    print("     Run STEP8_train.py first!")
    exit()

print(f"\n  Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("  ✅ Model loaded!\n")

# ─── Run validation on test set ───
print("  Running evaluation on test images...")
print("  " + "─" * 40)

metrics = model.val(data=YAML_PATH, split='test', verbose=True)

# ─── Print results in simple terms ───
map50    = metrics.box.map50
map5095  = metrics.box.map
precision = metrics.box.mp
recall    = metrics.box.mr

print("\n" + "=" * 60)
print("  📊 YOUR MODEL'S RESULTS")
print("=" * 60)
print(f"""
  METRIC EXPLANATIONS:
  ────────────────────────────────────────────────────
  mAP50 (Main Score)   : {map50:.4f} ({map50*100:.1f}%)
    → "Out of all signs, how accurately did I detect them?"
    → Above 0.7 (70%) = Good for a small dataset
    → Above 0.85 (85%) = Excellent

  Precision            : {precision:.4f} ({precision*100:.1f}%)
    → "When I say it's a stop sign, how often am I right?"
    → High precision = fewer false alarms

  Recall               : {recall:.4f} ({recall*100:.1f}%)
    → "Out of all real stop signs, how many did I find?"
    → High recall = fewer missed detections

  mAP50-95 (Strict)    : {map5095:.4f} ({map5095*100:.1f}%)
    → More strict version of mAP50
    → Harder to achieve — above 0.5 is good
  ────────────────────────────────────────────────────
""")

# ─── Rate the model ───
if map50 >= 0.85:
    rating = "🏆 EXCELLENT! Your model is performing very well."
elif map50 >= 0.70:
    rating = "✅ GOOD! Solid performance for a beginner dataset."
elif map50 >= 0.50:
    rating = "⚠️  FAIR. More data or training time will improve this."
else:
    rating = "❌ LOW. Check your annotations and dataset quality."

print(f"  Overall Rating: {rating}\n")

# ─── Plot training curves if CSV exists ───
csv_path = os.path.join(PROJECT_ROOT, "runs", "traffic_signs", "results.csv")

if os.path.exists(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training Progress", fontsize=16, fontweight='bold')

    # Loss curves
    if 'train/box_loss' in df.columns:
        axes[0,0].plot(df['train/box_loss'], label='Train', color='steelblue', linewidth=2)
        axes[0,0].plot(df['val/box_loss'],   label='Val',   color='orange',    linewidth=2)
        axes[0,0].set_title('Box Loss (↓ lower is better)')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)

        axes[0,1].plot(df['train/cls_loss'], label='Train', color='steelblue', linewidth=2)
        axes[0,1].plot(df['val/cls_loss'],   label='Val',   color='orange',    linewidth=2)
        axes[0,1].set_title('Classification Loss (↓ lower is better)')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)

    if 'metrics/mAP50(B)' in df.columns:
        axes[1,0].plot(df['metrics/mAP50(B)'], color='green', linewidth=2)
        axes[1,0].set_title('mAP@50 (↑ higher is better)')
        axes[1,0].set_xlabel('Epoch')
        axes[1,0].set_ylabel('mAP')
        axes[1,0].grid(True, alpha=0.3)
        axes[1,0].axhline(y=0.7, color='red', linestyle='--', alpha=0.5, label='70% target')
        axes[1,0].legend()

    if 'metrics/precision(B)' in df.columns:
        axes[1,1].plot(df['metrics/precision(B)'], label='Precision', color='purple', linewidth=2)
        axes[1,1].plot(df['metrics/recall(B)'],    label='Recall',    color='red',    linewidth=2)
        axes[1,1].set_title('Precision & Recall (↑ higher is better)')
        axes[1,1].set_xlabel('Epoch')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    curve_path = os.path.join(OUTPUT_DIR, "training_curves.png")
    plt.savefig(curve_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  ✅ Training curves saved to: {curve_path}")

print()
print("  NEXT STEP →  python scripts/STEP10_test_image.py")
print("=" * 60)
