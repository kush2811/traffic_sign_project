"""
STEP 2 — EXTRACT FRAMES FROM VIDEOS
=====================================================================
What this script does:
  - Reads all video files from raw_data/videos/
  - Pulls out 1 image every 10 frames (so you don't get duplicates)
  - Saves those images into extracted_frames/

Run this from inside the traffic_sign_project folder:
  python scripts/STEP2_extract_frames.py
=====================================================================
"""

import cv2
import os

# ─────────────────────────────────────────────────────────────────
# PATHS — built automatically so they always work no matter where
# you have this project saved on your computer
# ─────────────────────────────────────────────────────────────────
THIS_SCRIPT   = os.path.abspath(__file__)           # full path to this .py file
SCRIPTS_DIR   = os.path.dirname(THIS_SCRIPT)        # .../traffic_sign_project/scripts/
PROJECT_ROOT  = os.path.dirname(SCRIPTS_DIR)        # .../traffic_sign_project/

VIDEOS_FOLDER = os.path.join(PROJECT_ROOT, "raw_data", "videos")
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, "extracted_frames")

# How many frames to skip between saves.
# 10 = save 1 frame out of every 10 (so from a 30fps video you get 3 images/second)
# Increase this number if you are getting too many images
# Decrease it if you need more images
FRAME_INTERVAL = 10

# ─────────────────────────────────────────────────────────────────

def extract_frames_from_video(video_path, output_folder, frame_interval):
    """Extract frames from a single video file."""

    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"  ❌ ERROR: Cannot open this video: {video_path}")
        print(f"     Make sure it is a valid .mp4 / .avi / .mov / .mkv file")
        return 0

    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = int(cap.get(cv2.CAP_PROP_FPS))
    duration_sec = total_frames // fps if fps > 0 else 0

    print(f"\n  📹 Video: {os.path.basename(video_path)}")
    print(f"     Total frames : {total_frames}")
    print(f"     FPS          : {fps}")
    print(f"     Duration     : ~{duration_sec} seconds")
    print(f"     Saving every : {frame_interval} frames")
    print(f"     Expected ~{total_frames // frame_interval} images from this video")
    print(f"  ⏳ Extracting...")

    # Use the video filename (without extension) as a prefix for saved images
    # e.g.  myvideo.mp4  →  prefix = "myvideo"
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    frame_count = 0   # counts every frame we read
    saved_count = 0   # counts how many we actually saved

    while True:
        ret, frame = cap.read()

        # ret is False when the video has ended
        if not ret:
            break

        # Only save every Nth frame
        if frame_count % frame_interval == 0:
            filename  = f"{video_name}_frame_{saved_count:05d}.jpg"
            save_path = os.path.join(output_folder, filename)
            cv2.imwrite(save_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()

    print(f"  ✅ Done! Saved {saved_count} images")
    return saved_count


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

print("=" * 60)
print("  STEP 2 — EXTRACTING FRAMES FROM VIDEOS")
print("=" * 60)
print(f"\n  Looking for videos in: {VIDEOS_FOLDER}")
print(f"  Saving frames to     : {OUTPUT_FOLDER}\n")

# Check that the videos folder exists
if not os.path.exists(VIDEOS_FOLDER):
    print(f"  ❌ ERROR: Folder does not exist: {VIDEOS_FOLDER}")
    print(f"     Make sure you opened terminal inside traffic_sign_project/")
    exit()

# Supported video extensions
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV')

# Find all video files
all_videos = [
    f for f in os.listdir(VIDEOS_FOLDER)
    if f.endswith(VIDEO_EXTENSIONS)
]

if len(all_videos) == 0:
    print("  ⚠️  No video files found!")
    print(f"     Please copy your videos into: raw_data/videos/")
    print(f"     Supported formats: .mp4  .avi  .mov  .mkv")
    exit()

print(f"  Found {len(all_videos)} video(s): {all_videos}\n")

grand_total = 0

for video_file in all_videos:
    video_path = os.path.join(VIDEOS_FOLDER, video_file)
    count = extract_frames_from_video(video_path, OUTPUT_FOLDER, FRAME_INTERVAL)
    grand_total += count

print("\n" + "=" * 60)
print(f"  🎉 ALL DONE!")
print(f"  Total frames extracted: {grand_total}")
print(f"  Saved to: {OUTPUT_FOLDER}")
print("=" * 60)
print()
print("  NEXT STEP → Run:  python scripts/STEP3_clean_dataset.py")
