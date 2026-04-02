"""
STEP 10 — TEST ON A SINGLE IMAGE
=====================================================================
What this script does:
  - Loads your trained model
  - Runs it on one image you choose
  - Draws bounding boxes, labels, and confidence scores
  - Shows the result and saves it to output_results/

HOW TO USE:
  1. Open this file
  2. Change IMAGE_PATH to point to an image you want to test
  3. Run: python scripts/STEP10_test_image.py
=====================================================================
"""

import cv2
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────────────────────────
# ✏️  CHANGE THIS → path to the image you want to test
# ─────────────────────────────────────────────────────────────────
IMAGE_PATH = os.path.join(PROJECT_ROOT, "dataset", "images", "test", "IMG_2441.jpg")
# Example: IMAGE_PATH = r"C:\Users\you\Pictures\stop_sign.jpg"
# Or use any image from dataset/images/test/ folder

# Minimum confidence to show a detection (0.0 to 1.0)
# 0.5 = only show if model is 50% or more confident
CONFIDENCE = 0.5
# ─────────────────────────────────────────────────────────────────

from ultralytics import YOLO

MODEL_PATH = os.path.join(PROJECT_ROOT, "runs", "traffic_signs", "weights", "best.pt")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

# Color per class (BGR format for OpenCV)
# BGR = Blue, Green, Red (opposite of RGB!)
COLORS = [
    (0,   128, 255),   # bump_ahead            → orange
    (255, 0,   128),   # gap_in_median          → pink
    (0,   200, 100),   # go_slow                → green
    (200, 0,   200),   # narrow_bridge          → purple
    (0,   0,   255),   # no_entry               → red
    (0,   165, 255),   # no_overtaking          → light orange
    (255, 80,  0  ),   # no_right_turn          → deep orange
    (100, 0,   255),   # no_u_turn              → violet
    (255, 200, 0  ),   # one_way                → sky blue
    (0,   255, 200),   # pedestrian_crossing    → teal
    (0,   100, 255),   # petrol_pump_ahead      → blue-orange
    (128, 255, 0  ),   # roundabout             → lime
    (255, 0,   200),   # side_road_left         → magenta
    (50,  200, 255),   # speed_limit            → yellow
    (180, 0,   255),   # traffic_light          → deep purple
]

print("=" * 60)
print("  STEP 10 — TESTING ON A SINGLE IMAGE")
print("=" * 60)

# ─── Check model ───
if not os.path.exists(MODEL_PATH):
    print(f"\n  ❌ Trained model not found: {MODEL_PATH}")
    print("     Run STEP8_train.py first!")
    exit()

# ─── Check image ───
if not os.path.exists(IMAGE_PATH):
    print(f"\n  ❌ Image not found: {IMAGE_PATH}")
    print("\n  Fix: Open STEP10_test_image.py and change IMAGE_PATH")
    print("  Available test images:")
    test_dir = os.path.join(PROJECT_ROOT, "dataset", "images", "test")
    if os.path.exists(test_dir):
        imgs = [f for f in os.listdir(test_dir) if f.endswith(('.jpg','.jpeg','.png'))]
        for img in imgs[:10]:
            print(f"    {img}")
    exit()

print(f"\n  Model     : {MODEL_PATH}")
print(f"  Image     : {IMAGE_PATH}")
print(f"  Confidence: {CONFIDENCE}")

# ─── Load model ───
model = YOLO(MODEL_PATH)

# ─── Load image ───
image = cv2.imread(IMAGE_PATH)
h, w = image.shape[:2]
print(f"\n  Image size: {w} × {h} pixels")

# ─── Run prediction ───
print("  Running detection...")
results = model(image, conf=CONFIDENCE, verbose=False)

# ─── Draw detections ───
annotated = image.copy()
detection_count = 0

for result in results:
    if result.boxes is None:
        continue

    for box in result.boxes:
        conf     = float(box.conf.item())
        cls_id   = int(box.cls.item())
        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())

        class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
        color      = COLORS[cls_id] if cls_id < len(COLORS) else (128,128,128)

        # Draw box
        cv2.rectangle(annotated, (x1,y1), (x2,y2), color, thickness=3)

        # Label text: "stop: 94%"
        label = f"{class_name}: {conf*100:.0f}%"

        # Background for text (so it's readable on any background)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(annotated,
                      (x1, y1 - th - baseline - 6),
                      (x1 + tw + 4, y1),
                      color, -1)  # -1 = filled

        # White text on colored background
        cv2.putText(annotated, label,
                    (x1 + 2, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        detection_count += 1
        print(f"  ✅ Detected: {class_name:25} Confidence: {conf*100:.1f}%  Box: [{x1},{y1},{x2},{y2}]")

# ─── Summary ───
if detection_count == 0:
    print("\n  ℹ️  No traffic signs detected in this image.")
    print(f"     Try lowering CONFIDENCE from {CONFIDENCE} to 0.3")
else:
    print(f"\n  Total detections: {detection_count}")

# ─── Save output ───
output_filename = "result_" + os.path.basename(IMAGE_PATH)
output_path     = os.path.join(OUTPUT_DIR, output_filename)
cv2.imwrite(output_path, annotated)
print(f"\n  💾 Result saved to: {output_path}")

# ─── Show window ───
print("     Opening image window... (press any key to close)")
cv2.imshow("Traffic Sign Detection Result", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

print()
print("  NEXT STEP →  python scripts/STEP11_test_video.py")
print("=" * 60)
    