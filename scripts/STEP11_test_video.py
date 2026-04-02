"""
STEP 11 — TEST ON VIDEO
=====================================================================
What this script does:
  - Loads your trained model
  - Processes a video frame by frame
  - Draws bounding boxes on each frame in real-time
  - Saves the annotated video to output_results/

HOW TO USE:
  1. Open this file
  2. Change VIDEO_PATH to point to your video
  3. Run: python scripts/STEP11_test_video.py

KEYBOARD CONTROLS (while video is playing):
  Q = Quit / stop the video
  SPACE = Pause / resume
  S = Save current frame as image
=====================================================================
"""

import cv2
import os
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────────────────────────
# ✏️  CHANGE THIS → path to the video you want to test
# ─────────────────────────────────────────────────────────────────
VIDEO_PATH = r"C:\Users\kush_\OneDrive\Desktop\videos\IMG_2464.MOV"
# Example: VIDEO_PATH = r"C:\Users\you\Videos\dashcam.mp4"
# For WEBCAM: set VIDEO_PATH = 0  (uses your computer's camera)

CONFIDENCE  = 0.5     # Min confidence to show detection
SAVE_OUTPUT = True    # Save annotated video? True / False
SHOW_WINDOW = True    # Show live window? True / False (set False if very slow)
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
print("  STEP 11 — TESTING ON VIDEO")
print("=" * 60)

# ─── Check model ───
if not os.path.exists(MODEL_PATH):
    print(f"\n  ❌ Trained model not found: {MODEL_PATH}")
    print("     Run STEP8_train.py first!")
    exit()

# ─── Check video (skip check if webcam) ───
using_webcam = (VIDEO_PATH == 0)
if not using_webcam and not os.path.exists(VIDEO_PATH):
    print(f"\n  ❌ Video not found: {VIDEO_PATH}")
    print("  Fix: Open STEP11_test_video.py and change VIDEO_PATH")
    print("  Available videos:")
    vid_dir = os.path.join(PROJECT_ROOT, "raw_data", "videos")
    if os.path.exists(vid_dir):
        for v in os.listdir(vid_dir):
            print(f"    {v}")
    exit()

print(f"\n  Model  : {MODEL_PATH}")
if using_webcam:
    print(f"  Source : Webcam (live)")
else:
    print(f"  Video  : {VIDEO_PATH}")

# ─── Load model ───
print("\n  Loading model...")
model = YOLO(MODEL_PATH)
print("  ✅ Model ready!\n")

# ─── Open video ───
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("  ❌ Cannot open video/webcam!")
    exit()

fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if using_webcam:
    print(f"  Webcam: {width}×{height} @ {fps}fps")
else:
    duration = total // fps if fps > 0 else 0
    print(f"  Video  : {width}×{height} @ {fps}fps")
    print(f"  Length : ~{duration} seconds ({total} frames)")

# ─── Setup video writer ───
writer = None
output_video_path = None

if SAVE_OUTPUT and not using_webcam:
    video_name         = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    output_video_path  = os.path.join(OUTPUT_DIR, f"result_{video_name}.mp4")
    fourcc             = cv2.VideoWriter_fourcc(*'mp4v')
    writer             = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    print(f"  Output : {output_video_path}")

print("\n  ▶️  Starting detection...")
print("  Controls: Q = quit  |  SPACE = pause  |  S = save frame\n")

frame_num   = 0
paused      = False
saved_frames= 0
start_time  = time.time()

while True:
    if not paused:
        ret, frame = cap.read()

        if not ret:
            print("\n  ✅ Video ended!")
            break

        frame_num += 1

        # ─── Detect ───
        results = model(frame, conf=CONFIDENCE, verbose=False)

        # ─── Draw ───
        annotated = frame.copy()
        det_count = 0

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf   = float(box.conf.item())
                cls_id = int(box.cls.item())
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())

                name  = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                color = COLORS[cls_id] if cls_id < len(COLORS) else (128,128,128)

                cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 3)

                label = f"{name}: {conf*100:.0f}%"
                (tw,th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cv2.rectangle(annotated, (x1, y1-th-bl-8), (x1+tw+4, y1), color, -1)
                cv2.putText(annotated, label, (x1+2, y1-bl-2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
                det_count += 1

        # ─── Overlay: frame counter + FPS ───
        elapsed = time.time() - start_time
        fps_now = frame_num / elapsed if elapsed > 0 else 0

        cv2.putText(annotated, f"Frame: {frame_num}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(annotated, f"FPS: {fps_now:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(annotated, f"Detected: {det_count}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        if not using_webcam and total > 0:
            progress = frame_num / total * 100
            cv2.putText(annotated, f"{progress:.0f}%", (width-70, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # ─── Save frame to output video ───
        if writer:
            writer.write(annotated)

        # ─── Print progress every 30 frames ───
        if frame_num % 30 == 0 and not using_webcam:
            pct = frame_num/total*100 if total > 0 else 0
            print(f"  Frame {frame_num}/{total} ({pct:.0f}%)  |  FPS: {fps_now:.1f}  |  Detections: {det_count}")

    # ─── Show window ───
    if SHOW_WINDOW:
        display = annotated if not paused else annotated  # show last frame when paused
        # cv2.imshow("Traffic Sign Detection", display)

    # ─── Key controls ───
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == 27:   # Q or ESC = quit
        print("\n  ⏹️  Stopped by user")
        break
    elif key == ord(' '):              # SPACE = pause/resume
        paused = not paused
        print(f"  {'⏸  Paused' if paused else '▶️  Resumed'}")
    elif key == ord('s'):              # S = save current frame
        snap_path = os.path.join(OUTPUT_DIR, f"snapshot_{saved_frames:04d}.jpg")
        cv2.imwrite(snap_path, annotated)
        saved_frames += 1
        print(f"  📸 Snapshot saved: {snap_path}")

# ─── Cleanup ───
cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()

# ─── Summary ───
print("\n" + "=" * 60)
print("  🎉 VIDEO PROCESSING COMPLETE!")
print("=" * 60)
print(f"  Frames processed: {frame_num}")
if output_video_path:
    print(f"  Saved video to  : {output_video_path}")
if saved_frames > 0:
    print(f"  Snapshots saved : {saved_frames}")
print("=" * 60)
