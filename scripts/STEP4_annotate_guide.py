"""
STEP 4 — ANNOTATION GUIDE (READ THIS CAREFULLY)
=====================================================================
What this script does:
  - Checks your class folders have images
  - Creates a classes.txt file for LabelImg
  - Prints FULL annotation instructions

Run from inside traffic_sign_project folder:
  python scripts/STEP4_annotate_guide.py
=====================================================================
"""

import os
import subprocess
import sys

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEANED_DIR   = os.path.join(PROJECT_ROOT, "raw_data", "cleaned_images")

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

# ─────────────────────────────────────────────────────────────────
# Create classes.txt file (LabelImg needs this)
# ─────────────────────────────────────────────────────────────────
classes_file = os.path.join(PROJECT_ROOT, "classes.txt")
with open(classes_file, "w") as f:
    for name in CLASS_NAMES:
        f.write(name + "\n")

print("=" * 65)
print("  STEP 4 — ANNOTATION INSTRUCTIONS")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────
# Check how many images are in each class folder
# ─────────────────────────────────────────────────────────────────
print("\n  📊 Checking your class folders...\n")

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
total_to_annotate = 0
missing_classes = []

for class_name in CLASS_NAMES:
    class_path = os.path.join(CLEANED_DIR, class_name)

    if not os.path.exists(class_path):
        print(f"     ⚠️  Folder NOT created yet: cleaned_images/{class_name}/")
        missing_classes.append(class_name)
        continue

    images = [f for f in os.listdir(class_path) if f.endswith(IMAGE_EXTENSIONS)]
    count  = len(images)
    total_to_annotate += count

    status = "✅" if count >= 20 else ("⚠️ " if count > 0 else "❌")
    note   = "" if count >= 20 else (" ← needs more images" if count > 0 else " ← EMPTY")
    print(f"     {status} {class_name:<22} {count:>4} images{note}")

print(f"\n     Total images to annotate: {total_to_annotate}")

if missing_classes:
    print(f"\n  ⚠️  These folders don't exist yet:")
    for c in missing_classes:
        print(f"       cleaned_images/{c}/")
    print("\n     Please create them and move images there before annotating.")

# ─────────────────────────────────────────────────────────────────
# Print full annotation instructions
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  HOW TO ANNOTATE — FULL INSTRUCTIONS")
print("=" * 65)

print("""
  WHAT IS ANNOTATION?
  ───────────────────
  You draw a rectangle (bounding box) around each traffic sign
  in each image, and tell the computer what type of sign it is.
  This teaches the model WHERE signs appear and WHAT they are.

  ─────────────────────────────────────────────────────────────
  STEP A: Open LabelImg
  ─────────────────────────────────────────────────────────────
  In your terminal, type:
     labelImg

  If that doesn't work, try:
     python -m labelImg

  A window will open. Keep it open during annotation.

  ─────────────────────────────────────────────────────────────
  STEP B: Configure LabelImg (do this ONCE at the start)
  ─────────────────────────────────────────────────────────────
  1. On the LEFT side, find the format button (it says "PascalVOC")
     Click it UNTIL it shows "YOLO"  ← Very important!

  2. Click:  View (top menu) → Auto Save Mode  ✓ (enable it)
     This saves labels automatically when you go to next image.

  3. Click:  Edit (top menu) → Edit Label List
     Add each class name one by one:
       stop, speed_limit, no_entry, give_way, traffic_light,
       pedestrian_crossing, no_parking, one_way, roundabout, school_zone

     OR — easier way: close LabelImg, then reopen like this:
     In terminal, type:
       labelImg raw_data/cleaned_images/stop  raw_data/cleaned_images/stop  classes.txt

     (This opens with your images AND loads classes automatically)

  ─────────────────────────────────────────────────────────────
  STEP C: Open your first class folder
  ─────────────────────────────────────────────────────────────
  1. Click: "Open Dir" button on the left
  2. Navigate to: raw_data/cleaned_images/stop/
  3. Click: "Change Save Dir" button
  4. Navigate to the SAME folder: raw_data/cleaned_images/stop/
     (labels must be saved in the same folder as images)

  ─────────────────────────────────────────────────────────────
  STEP D: Draw bounding boxes
  ─────────────────────────────────────────────────────────────
  For each image:

  1. Press  W  on your keyboard to start drawing a box
  2. Click and drag a tight rectangle around the traffic sign
     ┌────────────────────────────────────────────────────┐
     │  TIGHT = only the sign itself, no extra background │
     │  Like this: [STOP]  not like:    [   STOP   ]     │
     └────────────────────────────────────────────────────┘
  3. Release the mouse — a popup appears asking for the class
  4. Select the correct class name from the list
  5. Press  D  to move to the next image
  6. Repeat

  Useful keyboard shortcuts:
    W  = Start drawing a box
    D  = Next image
    A  = Previous image
    Ctrl+Z = Undo last box
    Del    = Delete selected box

  ─────────────────────────────────────────────────────────────
  STEP E: Repeat for all 10 classes
  ─────────────────────────────────────────────────────────────
  After finishing the "stop" folder:
  1. Click "Open Dir" again
  2. Navigate to next class: raw_data/cleaned_images/speed_limit/
  3. Click "Change Save Dir" → same folder
  4. Annotate all images
  5. Repeat for all 10 classes

  ─────────────────────────────────────────────────────────────
  HOW TO CHECK YOUR LABELS WERE SAVED
  ─────────────────────────────────────────────────────────────
  After annotating a folder, you should see .txt files created
  ALONGSIDE each image:
    stop/
      ├── image001.jpg
      ├── image001.txt   ← label file (created by LabelImg)
      ├── image002.jpg
      ├── image002.txt
      └── ...

  Each .txt file contains one line per bounding box:
    0 0.523 0.412 0.156 0.203
    │   │      │     │    └─ height (as fraction of image height)
    │   │      │     └─ width (as fraction of image width)
    │   │      └─ y center (as fraction of image height)
    │   └─ x center (as fraction of image width)
    └─ class ID (0 = stop, 1 = speed_limit, etc.)

  ─────────────────────────────────────────────────────────────
  TIPS FOR GOOD ANNOTATION
  ─────────────────────────────────────────────────────────────
  ✅ Box should be TIGHT around the sign
  ✅ Include sign border, but not unnecessary background
  ✅ If a sign is partially cut off, still annotate it
  ✅ If multiple signs in one image, draw separate boxes for each
  ❌ Don't annotate signs smaller than your thumbnail nail
  ❌ Don't skip images — annotate every single one
""")

print("=" * 65)
print("  ✅ classes.txt created at:", classes_file)
print()
print("  NEXT STEP →")
print("  After you finish annotating ALL images,")
print("  run:  python scripts/STEP5_organize.py")
print("=" * 65)
