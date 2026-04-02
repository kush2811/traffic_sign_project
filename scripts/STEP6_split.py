"""
STEP 6 — SPLIT DATASET INTO TRAIN / VAL / TEST
=====================================================================
What this script does:
  - Takes all images from dataset/images/all/
  - Randomly splits them:  70% train, 20% val, 10% test
  - Copies images + labels to the correct split folders

Run from inside traffic_sign_project folder:
  python scripts/STEP6_split.py
=====================================================================
"""

import os
import shutil
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_ALL   = os.path.join(PROJECT_ROOT, "dataset", "images", "all")
LABELS_ALL   = os.path.join(PROJECT_ROOT, "dataset", "labels", "all")

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.20
TEST_RATIO  = 0.10

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

print("=" * 60)
print("  STEP 6 — SPLITTING DATASET")
print("=" * 60)

# ─── Check source folders ───
if not os.path.exists(IMAGES_ALL):
    print(f"  ❌ ERROR: Folder not found: {IMAGES_ALL}")
    print("     Run STEP5_organize.py first!")
    exit()

all_images = [f for f in os.listdir(IMAGES_ALL) if f.endswith(IMAGE_EXTENSIONS)]

if len(all_images) == 0:
    print("  ❌ ERROR: No images found in dataset/images/all/")
    print("     Run STEP5_organize.py first!")
    exit()

# ─── Shuffle randomly ───
random.seed(42)   # fixed seed = same split every time you run
random.shuffle(all_images)

total     = len(all_images)
train_end = int(total * TRAIN_RATIO)
val_end   = int(total * (TRAIN_RATIO + VAL_RATIO))

train_files = all_images[:train_end]
val_files   = all_images[train_end:val_end]
test_files  = all_images[val_end:]

print(f"\n  Total images found : {total}")
print(f"  Train split        : {len(train_files)} images ({len(train_files)/total*100:.1f}%)")
print(f"  Val split          : {len(val_files)} images ({len(val_files)/total*100:.1f}%)")
print(f"  Test split         : {len(test_files)} images ({len(test_files)/total*100:.1f}%)")

# ─── Copy function ───
def copy_split(file_list, split_name):
    img_dest = os.path.join(PROJECT_ROOT, "dataset", "images", split_name)
    lbl_dest = os.path.join(PROJECT_ROOT, "dataset", "labels", split_name)

    os.makedirs(img_dest, exist_ok=True)
    os.makedirs(lbl_dest, exist_ok=True)

    copied_imgs   = 0
    copied_labels = 0
    missing_labels= 0

    for img_file in file_list:
        # Copy image
        src_img = os.path.join(IMAGES_ALL, img_file)
        shutil.copy2(src_img, os.path.join(img_dest, img_file))
        copied_imgs += 1

        # Copy matching label
        label_file = os.path.splitext(img_file)[0] + ".txt"
        src_lbl    = os.path.join(LABELS_ALL, label_file)

        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, os.path.join(lbl_dest, label_file))
            copied_labels += 1
        else:
            missing_labels += 1

    print(f"\n  ✅ {split_name.upper()} split:")
    print(f"     Images : {copied_imgs}  →  dataset/images/{split_name}/")
    print(f"     Labels : {copied_labels}  →  dataset/labels/{split_name}/")
    if missing_labels:
        print(f"     ⚠️  {missing_labels} images have no label file (will be skipped in training)")


copy_split(train_files, "train")
copy_split(val_files,   "val")
copy_split(test_files,  "test")

print("\n" + "=" * 60)
print("  🎉 SPLIT COMPLETE!")
print("=" * 60)
print()
print("  NEXT STEP →  python scripts/STEP7_create_yaml.py")
