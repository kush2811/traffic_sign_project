"""
STEP 5 — ORGANIZE ANNOTATED DATA
=====================================================================
What this script does:
  - Collects all annotated images (.jpg) and their label files (.txt)
    from your class folders in cleaned_images/
  - Puts images into:  dataset/images/all/
  - Puts labels into:  dataset/labels/all/

Run ONLY after you have annotated all images in LabelImg.

Run from inside traffic_sign_project folder:
  python scripts/STEP5_organize.py
=====================================================================
"""

import os
import shutil

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEANED_DIR   = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images")
IMAGES_DEST   = os.path.join(PROJECT_ROOT, "dataset", "images", "all")
LABELS_DEST   = os.path.join(PROJECT_ROOT, "dataset", "labels", "all")

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

CLASS_NAMES = [
    "bump_ahead",          # 0
    "gap_in_median",       # 1
    "go_slow",             # 2
    "narrow_bridge",       # 3
    "no_entry",            # 4
    "no_overtaking",       # 5
    "no_right_turn",       # 6
    "no_u_turn",           # 7
    "one_way",             # 8
    "pedestrian_crossing", # 9
    "petrol_pump_ahead",   # 10
    "roundabout",          # 11
    "side_road_left",      # 12
    "speed_limit",         # 13
    "traffic_light",       # 14
]

print("=" * 60)
print("  STEP 5 — ORGANIZING ANNOTATED DATA")
print("=" * 60)

os.makedirs(IMAGES_DEST, exist_ok=True)
os.makedirs(LABELS_DEST, exist_ok=True)

total_images  = 0
total_labels  = 0
no_label_list = []  # images that have no matching label file

for class_name in CLASS_NAMES:
    class_path = os.path.join(CLEANED_DIR, class_name)

    if not os.path.exists(class_path):
        print(f"\n  ⚠️  Folder not found: cleaned_images/{class_name}/ — skipping")
        continue

    # Get all images in this class folder
    images = [f for f in os.listdir(class_path) if f.endswith(IMAGE_EXTENSIONS)]

    if not images:
        print(f"\n  ⚠️  No images found in: cleaned_images/{class_name}/")
        continue

    class_img_count   = 0
    class_label_count = 0

    for img_filename in images:
        img_src = os.path.join(class_path, img_filename)

        # Build label filename: same name, but .txt extension
        base_name   = os.path.splitext(img_filename)[0]
        label_file  = base_name + ".txt"
        label_src   = os.path.join(class_path, label_file)

        # Copy image
        shutil.copy2(img_src, os.path.join(IMAGES_DEST, img_filename))
        class_img_count += 1
        total_images    += 1

        # Copy label if it exists
        if os.path.exists(label_src):
            shutil.copy2(label_src, os.path.join(LABELS_DEST, label_file))
            class_label_count += 1
            total_labels      += 1
        else:
            no_label_list.append(f"{class_name}/{img_filename}")

    print(f"\n  📁 {class_name}:")
    print(f"     Images : {class_img_count}")
    print(f"     Labels : {class_label_count}")

    if class_label_count < class_img_count:
        missing = class_img_count - class_label_count
        print(f"     ⚠️  {missing} images have NO label file — did you annotate these?")

# ─── Summary ───
print("\n" + "=" * 60)
print("  📊 SUMMARY")
print("=" * 60)
print(f"  Total images copied : {total_images}")
print(f"  Total labels copied : {total_labels}")
print(f"  Missing labels      : {len(no_label_list)}")
print(f"\n  Images saved to : {IMAGES_DEST}")
print(f"  Labels saved to : {LABELS_DEST}")

if no_label_list:
    print(f"\n  ⚠️  These images have NO matching .txt label file:")
    for item in no_label_list[:10]:  # show max 10
        print(f"       {item}")
    if len(no_label_list) > 10:
        print(f"       ... and {len(no_label_list) - 10} more")
    print("\n     Go back to LabelImg and annotate these images,")
    print("     OR delete these images if they are not usable.")

if total_labels == 0:
    print("\n  ❌ ERROR: No label files found at all!")
    print("     Make sure you annotated images in LabelImg")
    print("     AND set the save format to YOLO (not PascalVOC)")
    print("     AND that labels saved to the same folder as images")
else:
    print("\n  NEXT STEP →  python scripts/STEP6_split.py")
print("=" * 60)
