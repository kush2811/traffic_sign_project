"""
VERIFY SETUP — Run this anytime to check your project status
=====================================================================
Shows you exactly what is done and what still needs to be done.

Run from inside traffic_sign_project folder:
  python scripts/CHECK_STATUS.py
=====================================================================
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def count_images(folder):
    if not os.path.exists(folder):
        return -1
    return len([f for f in os.listdir(folder)
                if f.lower().endswith(('.jpg','.jpeg','.png'))])

def count_labels(folder):
    if not os.path.exists(folder):
        return -1
    return len([f for f in os.listdir(folder) if f.endswith('.txt')])

def check(condition, label, detail=""):
    icon = "✅" if condition else "❌"
    line = f"  {icon}  {label}"
    if detail:
        line += f"  ({detail})"
    print(line)
    return condition

print()
print("╔══════════════════════════════════════════════════════════╗")
print("║        TRAFFIC SIGN PROJECT — STATUS CHECK               ║")
print("╚══════════════════════════════════════════════════════════╝")
print()

# ── Libraries ──
print("  LIBRARIES")
print("  " + "─" * 50)
try:
    import torch
    check(True, "PyTorch", torch.__version__)
    check(torch.cuda.is_available(),
          "CUDA (GPU support)",
          f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "No GPU — will use CPU (slower)")
except ImportError:
    check(False, "PyTorch — NOT installed", "run: pip install torch")

try:
    import cv2
    check(True, "OpenCV", cv2.__version__)
except ImportError:
    check(False, "OpenCV — NOT installed", "run: pip install opencv-python")

try:
    from ultralytics import YOLO
    import ultralytics
    check(True, "Ultralytics (YOLOv8)", ultralytics.__version__)
except ImportError:
    check(False, "Ultralytics — NOT installed", "run: pip install ultralytics")

# ── Raw Data ──
print()
print("  RAW DATA")
print("  " + "─" * 50)
raw_imgs    = count_images(os.path.join(PROJECT_ROOT, "raw_data", "images"))
raw_vids    = len([f for f in os.listdir(os.path.join(PROJECT_ROOT, "raw_data", "videos"))
                   if f.lower().endswith(('.mp4','.avi','.mov','.mkv'))])  \
              if os.path.exists(os.path.join(PROJECT_ROOT, "raw_data", "videos")) else 0

check(raw_imgs  > 0, f"Raw images in raw_data/images/",  f"{raw_imgs} images")
check(raw_vids  > 0, f"Videos in raw_data/videos/",      f"{raw_vids} videos")

# ── Extracted Frames ──
frames = count_images(os.path.join(PROJECT_ROOT, "extracted_frames"))
check(frames > 0, "Frames extracted from videos",
      f"{frames} frames" if frames >= 0 else "Run STEP2_extract_frames.py")

# ── Cleaned Images ──
cleaned = count_images(os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images"))
check(cleaned > 0, "Cleaned images",
      f"{cleaned} images" if cleaned >= 0 else "Run STEP3_clean_dataset.py")

# ── Annotation ──
print()
print("  ANNOTATION")
print("  " + "─" * 50)
CLASS_NAMES = [
    "bump_ahead", "gap_in_median", "go_slow", "narrow_bridge",
    "no_entry", "no_overtaking", "no_right_turn", "no_u_turn",
    "one_way", "pedestrian_crossing", "petrol_pump_ahead",
    "roundabout", "side_road_left", "speed_limit", "traffic_light"
]

for class_name in CLASS_NAMES:
    folder = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images", class_name)
    if not os.path.exists(folder):
        check(False, f"{class_name:<25}", "folder not created yet")
        continue
    imgs = count_images(folder)
    lbls = count_labels(folder)
    fully_annotated = (imgs > 0 and lbls >= imgs * 0.8)
    check(fully_annotated,
          f"{class_name:<25}",
          f"{imgs} images, {lbls} labels")

# ── Dataset Split ──
print()
print("  DATASET SPLIT")
print("  " + "─" * 50)
for split in ["train", "val", "test"]:
    img_count = count_images(os.path.join(PROJECT_ROOT, "dataset", "images", split))
    lbl_count = count_labels(os.path.join(PROJECT_ROOT, "dataset", "labels", split))
    check(img_count > 0, f"{split:<10}", f"{img_count} images, {lbl_count} labels")

# ── Config File ──
yaml_path = os.path.join(PROJECT_ROOT, "data.yaml")
check(os.path.exists(yaml_path), "data.yaml config file")

# ── Trained Model ──
print()
print("  TRAINING")
print("  " + "─" * 50)
best_pt = os.path.join(PROJECT_ROOT, "runs", "traffic_signs", "weights", "best.pt")
last_pt = os.path.join(PROJECT_ROOT, "runs", "traffic_signs", "weights", "last.pt")
check(os.path.exists(best_pt), "Trained model (best.pt)",
      f"{os.path.getsize(best_pt)//1024//1024} MB" if os.path.exists(best_pt) else "Run STEP8_train.py")
check(os.path.exists(last_pt), "Last checkpoint (last.pt)")

results_csv = os.path.join(PROJECT_ROOT, "runs", "traffic_signs", "results.csv")
if os.path.exists(results_csv):
    import csv
    with open(results_csv) as f:
        rows = list(csv.reader(f))
    check(True, f"Training history", f"{len(rows)-1} epochs recorded")

# ── Summary ──
print()
print("  " + "═" * 50)
print("  WHAT TO DO NEXT:")
print("  " + "─" * 50)

if raw_imgs == 0 and raw_vids == 0:
    print("  → Add images to raw_data/images/")
    print("  → Add videos to raw_data/videos/")
elif frames <= 0 and raw_vids > 0:
    print("  → Run: python scripts/STEP2_extract_frames.py")
elif cleaned <= 0:
    print("  → Run: python scripts/STEP3_clean_dataset.py")
elif not os.path.exists(best_pt):
    cleaned_dir = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images")
    has_labels  = any(
        os.path.exists(os.path.join(cleaned_dir, c)) and
        count_labels(os.path.join(cleaned_dir, c)) > 0
        for c in CLASS_NAMES
    )
    if not has_labels:
        print("  → Sort images into class folders, then annotate with LabelImg")
        print("  → Run: python scripts/STEP4_annotate_guide.py  (for instructions)")
    else:
        train_imgs = count_images(os.path.join(PROJECT_ROOT, "dataset", "images", "train"))
        if train_imgs <= 0:
            print("  → Run: python scripts/STEP5_organize.py")
            print("  → Run: python scripts/STEP6_split.py")
            print("  → Run: python scripts/STEP7_create_yaml.py")
        else:
            print("  → Run: python scripts/STEP8_train.py")
else:
    print("  → Model is trained! Test it:")
    print("     python scripts/STEP10_test_image.py")
    print("     python scripts/STEP11_test_video.py")

print()
