"""
SMART AUGMENTATION — Auto-detects image count per class
and creates exactly enough copies to reach TARGET_PER_CLASS images.

Your 15 classes:
  bump_ahead, gap_in_median, go_slow, narrow_bridge, no_entry,
  no_overtaking, no_right_turn, no_u_turn, one_way,
  pedestrian_crossing, petrol_pump_ahead, roundabout,
  side_road_left, speed_limit, traffic_light

Run: python scripts/SMART_AUGMENT.py
"""

import cv2
import os
import numpy as np
import random
import math

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEANED_DIR  = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images")

# ── Every class will be brought UP to this number ──
# Classes with fewer images get more copies made automatically
TARGET_PER_CLASS = 150

random.seed(42)
np.random.seed(42)

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')

# ── Your exact 15 classes ──
YOUR_CLASSES = [
    "bump_ahead",
    "gap_in_median",
    "go_slow",
    "narrow_bridge",
    "no_entry",
    "no_overtaking",
    "no_right_turn",
    "no_u_turn",
    "one_way",
    "pedestrian_crossing",
    "petrol_pump_ahead",
    "roundabout",
    "side_road_left",
    "speed_limit",
    "traffic_light",
]

# ──────────────────────────────────────────────────────────────────────
# AUGMENTATION FUNCTIONS
# Each function simulates a real-world condition your model will face
# ──────────────────────────────────────────────────────────────────────

def change_brightness(img):
    """Simulate sunny / cloudy / evening lighting."""
    factor = random.uniform(0.4, 1.8)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def rotate_image(img):
    """Simulate a slightly tilted sign or camera angle."""
    angle  = random.uniform(-25, 25)
    h, w   = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def flip_horizontal(img):
    """Flip horizontally — sign seen from other side of road."""
    return cv2.flip(img, 1)


def add_blur(img):
    """Simulate vehicle motion blur or fog."""
    k = random.choice([3, 5, 7])
    return cv2.GaussianBlur(img, (k, k), 0)


def zoom_in_out(img):
    """Simulate sign seen from closer or farther distance."""
    h, w   = img.shape[:2]
    scale  = random.uniform(0.65, 1.35)
    new_h  = int(h * scale)
    new_w  = int(w * scale)
    resized = cv2.resize(img, (new_w, new_h))

    if scale > 1.0:
        # Zoomed in → crop center back to original size
        y = (new_h - h) // 2
        x = (new_w - w) // 2
        return resized[y:y+h, x:x+w]
    else:
        # Zoomed out → pad edges with reflection
        pad_y = (h - new_h) // 2
        pad_x = (w - new_w) // 2
        padded = cv2.copyMakeBorder(resized, pad_y, h - new_h - pad_y,
                                    pad_x, w - new_w - pad_x,
                                    cv2.BORDER_REFLECT)
        return cv2.resize(padded, (w, h))


def add_noise(img):
    """Simulate cheap camera sensor noise."""
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def change_contrast(img):
    """Simulate different screen/weather contrast."""
    factor = random.uniform(0.6, 1.4)
    mean   = img.mean()
    result = (img.astype(np.float32) - mean) * factor + mean
    return np.clip(result, 0, 255).astype(np.uint8)


def add_shadow(img):
    """Simulate tree shadow or partial shade falling on sign."""
    h, w  = img.shape[:2]
    shadow_img = img.copy().astype(np.float32)

    # Random horizontal strip shadow
    y1 = random.randint(0, h // 2)
    y2 = random.randint(h // 2, h)
    shadow_img[y1:y2, :] *= random.uniform(0.3, 0.6)
    return np.clip(shadow_img, 0, 255).astype(np.uint8)


def perspective_warp(img):
    """Simulate viewing sign from a slight angle (not straight-on)."""
    h, w = img.shape[:2]
    margin = int(min(h, w) * 0.15)

    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst = np.float32([
        [random.randint(0, margin),          random.randint(0, margin)],
        [w - random.randint(0, margin),      random.randint(0, margin)],
        [random.randint(0, margin),          h - random.randint(0, margin)],
        [w - random.randint(0, margin),      h - random.randint(0, margin)],
    ])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_crop_and_resize(img):
    """Randomly crop a region and resize back — simulates partial view."""
    h, w   = img.shape[:2]
    crop_f = random.uniform(0.75, 0.95)
    ch, cw = int(h * crop_f), int(w * crop_f)
    y = random.randint(0, h - ch)
    x = random.randint(0, w - cw)
    cropped = img[y:y+ch, x:x+cw]
    return cv2.resize(cropped, (w, h))


# ── Master augment function: applies a random combo of the above ──
ALL_AUGMENTATIONS = [
    change_brightness,
    rotate_image,
    add_blur,
    zoom_in_out,
    add_noise,
    change_contrast,
    add_shadow,
    perspective_warp,
    random_crop_and_resize,
]

def augment_image(img):
    """Apply 2–4 random augmentations in a random order."""
    ops    = random.sample(ALL_AUGMENTATIONS, k=random.randint(2, 4))
    result = img.copy()
    for op in ops:
        result = op(result)

    # 50% chance to also flip
    if random.random() > 0.5:
        result = flip_horizontal(result)

    return result


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

print()
print("╔══════════════════════════════════════════════════════════════╗")
print("║          SMART AUGMENTATION — 15 CLASS TRAFFIC SIGNS        ║")
print(f"║          Target per class: {TARGET_PER_CLASS} images{' ' * (32 - len(str(TARGET_PER_CLASS)))}║")
print("╚══════════════════════════════════════════════════════════════╝")
print()

grand_original = 0
grand_created  = 0
skipped        = []

for class_name in YOUR_CLASSES:
    class_path = os.path.join(CLEANED_DIR, class_name)

    # ── Check folder exists ──
    if not os.path.exists(class_path):
        print(f"  ⚠️  FOLDER NOT FOUND: cleaned_images/{class_name}/")
        print(f"     Create this folder and add images, then re-run.")
        skipped.append(class_name)
        continue

    # ── Count existing images ──
    existing = [f for f in os.listdir(class_path) if f.endswith(IMAGE_EXTS)]

    if len(existing) == 0:
        print(f"  ⚠️  EMPTY FOLDER: {class_name}/ — skipping")
        skipped.append(class_name)
        continue

    n_original = len(existing)
    grand_original += n_original

    # ── How many MORE images do we need? ──
    if n_original >= TARGET_PER_CLASS:
        print(f"  ✅ {class_name:<25} Already has {n_original} images — no augmentation needed")
        continue

    needed           = TARGET_PER_CLASS - n_original
    copies_per_img   = math.ceil(needed / n_original)   # how many copies per original

    print(f"\n  📁 {class_name}")
    print(f"     Original images : {n_original}")
    print(f"     Need to create  : {needed} more  ({copies_per_img} copies per original image)")

    created_count = 0

    for img_file in existing:
        img_path = os.path.join(class_path, img_file)
        img      = cv2.imread(img_path)

        if img is None:
            print(f"     ⚠️  Cannot read: {img_file} — skipping")
            continue

        base_name = os.path.splitext(img_file)[0]

        for i in range(copies_per_img):
            if created_count >= needed:
                break   # stop once we hit the target

            aug_img  = augment_image(img)
            aug_name = f"{base_name}_aug_{i:03d}.jpg"
            aug_path = os.path.join(class_path, aug_name)
            cv2.imwrite(aug_path, aug_img)
            created_count += 1

        if created_count >= needed:
            break

    grand_created += created_count
    total_after    = n_original + created_count
    print(f"     Created         : {created_count} augmented images")
    print(f"     Total now       : {total_after}  {'✅' if total_after >= TARGET_PER_CLASS else '⚠️ '}")


# ──────────────────────────────────────────────────────────────────────
# FINAL SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────
print()
print("═" * 60)
print("  FINAL CLASS COUNTS")
print("═" * 60)
print(f"  {'CLASS':<28} {'TOTAL IMAGES':>12}  STATUS")
print("  " + "─" * 54)

total_all = 0
for class_name in YOUR_CLASSES:
    class_path = os.path.join(CLEANED_DIR, class_name)
    if not os.path.exists(class_path):
        print(f"  {class_name:<28} {'MISSING':>12}  ❌")
        continue
    count = len([f for f in os.listdir(class_path) if f.endswith(IMAGE_EXTS)])
    total_all += count
    bar    = "▓" * min(count // 5, 20)
    status = "✅" if count >= TARGET_PER_CLASS else ("⚠️ " if count >= 50 else "❌")
    print(f"  {class_name:<28} {count:>8} imgs  {status}  {bar}")

print("  " + "─" * 54)
print(f"  {'TOTAL':<28} {total_all:>8} imgs")
print()
print(f"  Original images : {grand_original}")
print(f"  Augmented added : {grand_created}")
print(f"  Grand total     : {grand_original + grand_created}")

if skipped:
    print(f"\n  ⚠️  Skipped (folder missing or empty): {skipped}")
    print(f"     Create these folders, add images, then re-run this script.")

print()
print("═" * 60)
print("  NEXT STEP →  python scripts/STEP4_annotate_guide.py")
print("               Then annotate ALL images in LabelImg")
print("═" * 60)
print()
