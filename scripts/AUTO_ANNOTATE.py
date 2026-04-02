"""
AUTO ANNOTATION USING YOLO-WORLD
=====================================================================
Uses YOLO-World model — already included in ultralytics.
NO extra installations needed. Works on CPU. Works on Windows.

Run:
  python scripts/AUTO_ANNOTATE.py
=====================================================================
"""

import os
import cv2
from ultralytics import YOLOWorld

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEANED_DIR  = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images")

CLASS_TO_ID = {
    "bump_ahead"           : 0,
    "gap_in_median"        : 1,
    "go_slow"              : 2,
    "narrow_bridge"        : 3,
    "no_entry"             : 4,
    "no_overtaking"        : 5,
    "no_right_turn"        : 6,
    "no_u_turn"            : 7,
    "one_way"              : 8,
    "pedestrian_crossing"  : 9,
    "petrol_pump_ahead"    : 10,
    "roundabout"           : 11,
    "side_road_left"       : 12,
    "speed_limit"          : 13,
    "traffic_light"        : 14,
}

CLASS_PROMPTS = {

    "bump_ahead": [
        "triangular warning road sign with speed breaker hump symbol black on yellow or white background",
        "traffic sign showing bump or speed breaker ahead triangular shape"
    ],

    "gap_in_median": [
        "triangular warning sign showing opening gap in road divider median symbol",
        "road sign indicating break in central divider with black symbol"
    ],

    "go_slow": [
        "road sign board with text GO SLOW written in black letters",
        "traffic sign with clear words go slow rectangular board roadside",
        "yellow or white signboard displaying go slow warning text not advertisement"
    ],

    "narrow_bridge": [
        "triangular warning sign with two converging lines symbol indicating narrow bridge"
    ],

    "no_entry": [
        "red circular road sign with white horizontal bar in center no entry symbol"
    ],

    "no_overtaking": [
        "circular road sign with two cars one red and one black indicating no overtaking"
    ],

    "no_right_turn": [
        "circular sign with black right turn arrow crossed by red slash"
    ],

    "no_u_turn": [
        "circular sign with u turn arrow crossed by red slash"
    ],

    "one_way": [
        "rectangular blue or white road sign with single arrow pointing direction one way",
        "one way traffic sign with bold arrow symbol indicating direction not advertisement"
    ],

    "pedestrian_crossing": [
        "triangular road sign with human walking symbol on zebra crossing black icon",
        "pedestrian crossing sign with person walking stripes road symbol"
    ],

    "petrol_pump_ahead": [
        "road sign with fuel pump icon indicating petrol station ahead"
    ],

    "roundabout": [
        "circular or triangular sign with circular arrows indicating roundabout"
    ],

    "side_road_left": [
        "triangular warning sign with side road joining from left symbol"
    ],

    "speed_limit": [
        "circular road sign with number inside indicating maximum speed limit black number red border"
    ],

    "traffic_light": [
        "road sign showing traffic signal with red yellow green lights vertically"
    ]
}

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
CONFIDENCE = 0.15


def save_yolo_label(boxes_xyxy, class_id, img_w, img_h, save_path):
    lines = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        x_center = max(0.001, min(0.999, ((x1 + x2) / 2) / img_w))
        y_center = max(0.001, min(0.999, ((y1 + y2) / 2) / img_h))
        width    = max(0.001, min(0.999, (x2 - x1) / img_w))
        height   = max(0.001, min(0.999, (y2 - y1) / img_h))
        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    with open(save_path, 'w') as f:
        f.write('\n'.join(lines))
    return len(lines)


def fallback_fullimage_label(class_id, save_path):
    with open(save_path, 'w') as f:
        f.write(f"{class_id} 0.500000 0.500000 0.850000 0.850000\n")


print()
print("======================================================")
print("  AUTO ANNOTATION USING YOLO-WORLD")
print("  No extra installs needed!")
print("======================================================")
print()
print("  Loading YOLO-World model...")
print("  (Downloads ~50MB first time)")
print()

model = YOLOWorld("yolov8s-world.pt")
print("  Model loaded!\n")

grand_total    = 0
grand_detected = 0
grand_fallback = 0

for class_name, class_id in CLASS_TO_ID.items():
    class_path = os.path.join(CLEANED_DIR, class_name)

    if not os.path.exists(class_path):
        print(f"  WARNING: MISSING FOLDER: {class_name}/ - skipping")
        continue

    images = [f for f in os.listdir(class_path) if f.endswith(IMAGE_EXTS)]
    if not images:
        print(f"  WARNING: EMPTY: {class_name}/ - skipping")
        continue

    prompt = CLASS_PROMPTS[class_name]
    model.set_classes(prompt)

    print(f"\n  {class_name}  ({len(images)} images)")
    print(f"     Looking for: '{prompt}'")
    print(f"     Progress: ", end="", flush=True)

    class_detected = 0
    class_fallback = 0

    for img_file in images:
        img_path   = os.path.join(class_path, img_file)
        label_path = os.path.join(class_path, os.path.splitext(img_file)[0] + ".txt")

        if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
            print(".", end="", flush=True)
            grand_detected += 1
            grand_total    += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]

        try:
            results = model.predict(img_path, conf=CONFIDENCE, verbose=False)
            boxes   = results[0].boxes

            if boxes is not None and len(boxes) > 0:
                save_yolo_label(boxes.xyxy.cpu().numpy(), class_id, w, h, label_path)
                class_detected += 1
                grand_detected += 1
                print("OK", end=" ", flush=True)
            else:
                fallback_fullimage_label(class_id, label_path)
                class_fallback += 1
                grand_fallback += 1
                print("F", end="", flush=True)

        except Exception as e:
            fallback_fullimage_label(class_id, label_path)
            class_fallback += 1
            grand_fallback += 1
            print("?", end="", flush=True)

        grand_total += 1

    print()
    print(f"     Auto-detected: {class_detected}  |  Fallback: {class_fallback}")


print()
print("=" * 60)
print("  AUTO ANNOTATION COMPLETE!")
print("=" * 60)
print(f"  Auto-detected : {grand_detected}")
print(f"  Fallback boxes: {grand_fallback}")
print(f"  Total labeled : {grand_detected + grand_fallback}")
print()
print("  LABEL COUNT PER CLASS:")
print("  " + "-" * 50)
for class_name in CLASS_TO_ID.keys():
    class_path = os.path.join(CLEANED_DIR, class_name)
    if not os.path.exists(class_path):
        continue
    imgs = len([f for f in os.listdir(class_path) if f.endswith(IMAGE_EXTS)])
    txts = len([f for f in os.listdir(class_path) if f.endswith('.txt')])
    pct  = (txts / imgs * 100) if imgs > 0 else 0
    icon = "OK" if txts >= imgs * 0.95 else "!!"
    print(f"  [{icon}] {class_name:<28} {imgs:>4} images  {txts:>4} labels  ({pct:.0f}%)")

print()
print("  NEXT STEP -> python scripts/STEP5_organize.py")
print("=" * 60)