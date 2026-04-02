"""
STEP 7 — CREATE data.yaml  (Updated for your 15 classes)
Run: python scripts/STEP7_create_yaml.py
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAML_PATH    = os.path.join(PROJECT_ROOT, "data.yaml")

train_path = os.path.join(PROJECT_ROOT, "dataset", "images", "train").replace("\\", "/")
val_path   = os.path.join(PROJECT_ROOT, "dataset", "images", "val").replace("\\", "/")
test_path  = os.path.join(PROJECT_ROOT, "dataset", "images", "test").replace("\\", "/")

yaml_content = f"""# Traffic Sign Detection — 15 Indian Road Sign Classes
train: {train_path}
val:   {val_path}
test:  {test_path}

nc: 15

names:
  0: bump_ahead
  1: gap_in_median
  2: go_slow
  3: narrow_bridge
  4: no_entry
  5: no_overtaking
  6: no_right_turn
  7: no_u_turn
  8: one_way
  9: pedestrian_crossing
  10: petrol_pump_ahead
  11: roundabout
  12: side_road_left
  13: speed_limit
  14: traffic_light
"""

with open(YAML_PATH, "w") as f:
    f.write(yaml_content)

print("=" * 60)
print("  STEP 7 — data.yaml CREATED  (15 classes)")
print("=" * 60)
print(yaml_content)

for name, path in [("train", train_path), ("val", val_path), ("test", test_path)]:
    if os.path.exists(path):
        count = len([f for f in os.listdir(path)
                     if f.lower().endswith(('.jpg','.jpeg','.png'))])
        print(f"  ✅ {name:<6} → {count} images found")
    else:
        print(f"  ❌ {name:<6} → not found — run STEP6_split.py first")

print()
print("  NEXT STEP →  python scripts/STEP8_train.py")
print("=" * 60)
