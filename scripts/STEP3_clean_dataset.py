"""
STEP 3 — CLEAN YOUR DATASET
=====================================================================
What this script does:
  - Combines your raw images + extracted video frames into one folder
  - Removes blurry images automatically
  - Removes images that are too dark or too bright
  - Saves the good images to: raw_data/cleaned_images/

Run from inside traffic_sign_project folder:
  python scripts/STEP3_clean_dataset.py
=====================================================================
"""

import cv2
import os
import shutil

# ─────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────
PROJECT_ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_IMAGES       = os.path.join(PROJECT_ROOT, "raw_data", "images")
EXTRACTED_FRAMES = os.path.join(PROJECT_ROOT, "extracted_frames")
COMBINED         = os.path.join(PROJECT_ROOT, "raw_data", "all_combined")
CLEANED          = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images")

# ─────────────────────────────────────────────────────────────────
# SETTINGS — adjust these if too many images are being removed
# ─────────────────────────────────────────────────────────────────
BLUR_THRESHOLD        = 80    # Lower = keep more images (less strict)
                               # Higher = stricter (removes more blurry images)
DARK_THRESHOLD        = 25    # Images darker than this are removed
BRIGHT_THRESHOLD      = 230   # Images brighter than this are removed

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

# ─────────────────────────────────────────────────────────────────

def is_blurry(image_path, threshold):
    """
    Measures sharpness using Laplacian variance.
    High variance = sharp (lots of edges)
    Low variance  = blurry (few edges)
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True  # Can't read = treat as bad

    variance = cv2.Laplacian(img, cv2.CV_64F).var()
    return variance < threshold


def is_bad_brightness(image_path, dark_thresh, bright_thresh):
    """
    Measures average brightness of the image.
    0 = completely black, 255 = completely white.
    """
    img = cv2.imread(image_path)
    if img is None:
        return True

    brightness = img.mean()
    return brightness < dark_thresh or brightness > bright_thresh


def collect_images_from_folder(folder, dest_folder, prefix=""):
    """Copy all images from folder into dest_folder."""
    count = 0
    if not os.path.exists(folder):
        return 0

    for filename in os.listdir(folder):
        if filename.endswith(IMAGE_EXTENSIONS):
            src = os.path.join(folder, filename)
            # Add prefix to avoid filename collisions between different sources
            new_name = prefix + filename if prefix else filename
            dst = os.path.join(dest_folder, new_name)
            shutil.copy2(src, dst)
            count += 1
    return count


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 3 — CLEANING DATASET")
print("=" * 60)

# ── 1. Combine raw images + extracted frames ──
print("\n  📁 Step 3a: Combining all images into one folder...")
os.makedirs(COMBINED, exist_ok=True)

count_raw     = collect_images_from_folder(RAW_IMAGES, COMBINED, prefix="raw_")
count_frames  = collect_images_from_folder(EXTRACTED_FRAMES, COMBINED, prefix="frame_")

print(f"     Raw images collected     : {count_raw}")
print(f"     Extracted frames copied  : {count_frames}")
print(f"     Total before cleaning    : {count_raw + count_frames}")

# ── 2. Clean and save good images ──
print(f"\n  🧹 Step 3b: Removing bad images...")
os.makedirs(CLEANED, exist_ok=True)

total           = 0
kept            = 0
removed_unread  = 0
removed_blurry  = 0
removed_dark_br = 0

for filename in sorted(os.listdir(COMBINED)):
    if not filename.endswith(IMAGE_EXTENSIONS):
        continue

    total += 1
    filepath = os.path.join(COMBINED, filename)

    # Check: Can we even read it?
    test = cv2.imread(filepath)
    if test is None:
        print(f"     ❌ Cannot read (corrupt): {filename}")
        removed_unread += 1
        continue

    # Check: Is it blurry?
    if is_blurry(filepath, BLUR_THRESHOLD):
        print(f"     🌫️  Blurry: {filename}")
        removed_blurry += 1
        continue

    # Check: Is it too dark or too bright?
    if is_bad_brightness(filepath, DARK_THRESHOLD, BRIGHT_THRESHOLD):
        print(f"     🌑 Too dark / too bright: {filename}")
        removed_dark_br += 1
        continue

    # Passed all checks — keep it
    shutil.copy2(filepath, os.path.join(CLEANED, filename))
    kept += 1

# ── 3. Summary ──
print("\n" + "=" * 60)
print("  📊 CLEANING RESULTS")
print("=" * 60)
print(f"  Total images checked    : {total}")
print(f"  ✅ Kept (good images)   : {kept}")
print(f"  ❌ Removed (unreadable) : {removed_unread}")
print(f"  🌫️  Removed (blurry)    : {removed_blurry}")
print(f"  🌑 Removed (dark/bright): {removed_dark_br}")
print(f"\n  Good images saved to    : {CLEANED}")
print("=" * 60)

if kept == 0:
    print("\n  ⚠️  WARNING: Zero images were kept!")
    print("     Try lowering BLUR_THRESHOLD to 50 in this script.")
    print("     Open the script and change:  BLUR_THRESHOLD = 80  →  BLUR_THRESHOLD = 50")
elif kept < 50:
    print(f"\n  ⚠️  Only {kept} images — this may not be enough to train a good model.")
    print("     Try to collect more images. Aim for at least 50-100 images per class.")

print()
print("  NEXT STEP →")
print("  Manually go into raw_data/cleaned_images/ and sort")
print("  your images into class sub-folders like this:")
print()
print("    cleaned_images/")
print("      ├── stop/")
print("      ├── speed_limit/")
print("      ├── no_entry/")
print("      ├── give_way/")
print("      ├── traffic_light/")
print("      ├── pedestrian_crossing/")
print("      ├── no_parking/")
print("      ├── one_way/")
print("      ├── roundabout/")
print("      └── school_zone/")
print()
print("  After sorting → Run:  python scripts/STEP4_annotate_guide.py")
