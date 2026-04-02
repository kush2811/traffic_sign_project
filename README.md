╔══════════════════════════════════════════════════════════════════════════════╗
║     TRAFFIC SIGN DETECTION & RECOGNITION — COMPLETE PROJECT GUIDE            ║
║     Model: YOLOv8s  |  Classes: 15 Indian Road Signs  |  Images: 2250+       ║
╚══════════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  READ THIS FIRST — MOST IMPORTANT RULE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ALWAYS open your terminal INSIDE this folder before running any script.

  In VS Code:
    File → Open Folder → select traffic_sign_project
    Terminal → New Terminal
    Your terminal must show:  traffic_sign_project>

  If you open terminal elsewhere, all folder paths will break and
  scripts will appear to run but produce empty folders.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PROJECT OVERVIEW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  What this project does:
    → Detects Indian traffic signs in images and videos in real time
    → Classifies them into 15 categories
    → Draws bounding boxes with class name and confidence score
    → Works on both static images and live video frames

  Tech stack:
    → Python 3.10
    → YOLOv8s (You Only Look Once — object detection model)
    → Transfer learning from COCO pretrained weights
    → PyTorch + OpenCV + Ultralytics

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  YOUR 15 TRAFFIC SIGN CLASSES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ID  | Class Name            | Sign Description
  ----+-----------------------+------------------------------------------
   0  | bump_ahead            | Speed hump / road bump warning triangle
   1  | gap_in_median         | Gap in median divider sign
   2  | go_slow               | Go Slow cautionary sign
   3  | narrow_bridge         | Narrow bridge ahead warning sign
   4  | no_entry              | No Entry — red circle with white bar
   5  | no_overtaking         | No Overtaking — two cars with cross
   6  | no_right_turn         | No Right Turn — arrow with cross
   7  | no_u_turn             | No U-Turn — U arrow with cross
   8  | one_way               | One Way — directional arrow sign
   9  | pedestrian_crossing   | Pedestrian / Zebra crossing sign
  10  | petrol_pump_ahead     | Petrol Pump / Fuel Station ahead
  11  | roundabout            | Roundabout — circular arrow sign
  12  | side_road_left        | Side Road Left — T junction sign
  13  | speed_limit           | Speed Limit number sign (40/60/80 etc)
  14  | traffic_light         | Traffic Light / Signal ahead

  ⚠️  CRITICAL: This order must NEVER change.
      Class ID 0 must always be bump_ahead.
      Class ID 14 must always be traffic_light.
      Changing this order will break your trained model.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FOLDER STRUCTURE — WHAT GOES WHERE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  traffic_sign_project/
  │
  ├── raw_data/
  │   ├── images/          ← PUT YOUR RAW PHOTOS HERE (.jpg / .png)
  │   ├── videos/          ← PUT YOUR RAW VIDEOS HERE (.mp4 / .avi / .mov)
  │   ├── all_combined/    ← Auto-created: raw images + frames merged
  │   └── cleaned_images/  ← Auto-created: bad images removed
  │       ├── bump_ahead/
  │       ├── gap_in_median/
  │       ├── go_slow/
  │       ├── narrow_bridge/
  │       ├── no_entry/
  │       ├── no_overtaking/
  │       ├── no_right_turn/
  │       ├── no_u_turn/
  │       ├── one_way/
  │       ├── pedestrian_crossing/
  │       ├── petrol_pump_ahead/
  │       ├── roundabout/
  │       ├── side_road_left/
  │       ├── speed_limit/
  │       └── traffic_light/
  │
  ├── extracted_frames/    ← Auto-created: frames pulled from videos
  │
  ├── dataset/             ← Auto-created: final split dataset
  │   ├── images/
  │   │   ├── all/         ← all images combined before splitting
  │   │   ├── train/       ← 70% of images used for training
  │   │   ├── val/         ← 20% of images used for validation
  │   │   └── test/        ← 10% of images used for final testing
  │   └── labels/
  │       ├── all/         ← all label .txt files combined
  │       ├── train/       ← labels matching train images
  │       ├── val/         ← labels matching val images
  │       └── test/        ← labels matching test images
  │
  ├── scripts/             ← ALL PYTHON SCRIPTS (run these in order)
  ├── runs/                ← Auto-created: training results saved here
  │   └── traffic_signs/
  │       ├── weights/
  │       │   ├── best.pt  ← YOUR TRAINED MODEL (use this for testing)
  │       │   └── last.pt  ← Model from final epoch
  │       ├── results.csv  ← Training numbers per epoch
  │       └── results.png  ← Training graph image
  ├── models/              ← Optional: copy best.pt here for backup
  ├── output_results/      ← Test results: annotated images and videos
  └── data.yaml            ← Auto-created: YOLO dataset config file

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  COMPLETE STEP-BY-STEP PROCESS WE FOLLOWED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 1 — ONE TIME SETUP                                 ║
  ╚═══════════════════════════════════════════════════════════╝

  STEP 1 — Install all required libraries
  ────────────────────────────────────────
  Command:   pip install -r requirements.txt

  Libraries installed:
    torch torchvision torchaudio  → Deep learning framework
    ultralytics                   → YOLOv8 model
    opencv-python                 → Image and video processing
    numpy                         → Math and array operations
    matplotlib                    → Plotting graphs
    Pillow                        → Image loading
    seaborn                       → Confusion matrix visualization
    scikit-learn                  → Accuracy metrics
    albumentations                → Image augmentation
    pandas                        → Reading training results CSV
    supervision                   → Detection utilities

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 2 — DATA COLLECTION                                ║
  ╚═══════════════════════════════════════════════════════════╝

  STEP 2 — Add raw data
  ──────────────────────
  Manual step — no script needed.
    → Copy all your photos (.jpg / .png) into:  raw_data/images/
    → Copy all your videos (.mp4 / .avi / .mov) into:  raw_data/videos/

  STEP 3 — Extract video frames
  ──────────────────────────────
  Command:   python scripts/STEP2_extract_frames.py

  What it does:
    → Opens every video in raw_data/videos/
    → Saves 1 frame every 10 frames (avoids duplicate frames)
    → Saves extracted frames to: extracted_frames/

  Expected output:
    📹 Processing: myvideo.mp4
       Total frames: 1800  |  Saving every: 10 frames
    ✅ Done! Extracted 180 images
    Total frames extracted: 180

  STEP 4 — Clean bad images
  ──────────────────────────
  Command:   python scripts/STEP3_clean_dataset.py

  What it does:
    → Merges raw_data/images/ + extracted_frames/ into one folder
    → Removes blurry images (Laplacian blur detection)
    → Removes images that are too dark or too bright
    → Saves good images to: raw_data/cleaned_images/

  Expected output:
    Total images: 300
    ✅ Kept: 265
    🌫️  Removed (blurry): 25
    🌑  Removed (dark/bright): 10

  STEP 5 — Sort images into class folders  [MANUAL]
  ──────────────────────────────────────────────────
  No script — do this manually in File Explorer.

  Inside raw_data/cleaned_images/ create one folder per class:
    bump_ahead / gap_in_median / go_slow / narrow_bridge / no_entry /
    no_overtaking / no_right_turn / no_u_turn / one_way /
    pedestrian_crossing / petrol_pump_ahead / roundabout /
    side_road_left / speed_limit / traffic_light

  Drag each image into the correct folder based on which sign is in it.

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 3 — AUGMENTATION (multiply small dataset)          ║
  ╚═══════════════════════════════════════════════════════════╝

  WHY WE NEEDED THIS:
  Most classes had only 5–8 original images.
  Training needs at least 50–150 images per class.
  Augmentation creates variations of existing images automatically.

  STEP 6 — Smart Augmentation
  ────────────────────────────
  Command:   python scripts/SMART_AUGMENT.py

  What it does:
    → Checks how many images each class folder has
    → Automatically calculates how many copies are needed
    → Creates variations until every class has ~150 images
    → Applies these transformations randomly per image:
        • Brightness change    → simulates day/night/cloudy
        • Rotation ±25°        → simulates tilted signs/camera
        • Horizontal flip      → simulates sign on other side of road
        • Gaussian blur        → simulates motion or fog
        • Zoom in/out          → simulates different distances
        • Random noise         → simulates cheap camera
        • Contrast change      → simulates different conditions
        • Shadow overlay       → simulates tree/building shadows
        • Perspective warp     → simulates viewing from angle
        • Random crop resize   → simulates partial view

  Result: Each class goes from 5–8 images → 150 images
  Total dataset: ~2250 images across 15 classes

  Expected output:
    📁 bump_ahead
       Original: 6  →  After: 150  ✅
    📁 no_entry
       Original: 22  →  After: 150  ✅
    Grand total: 2250 images

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 4 — AUTO ANNOTATION                                ║
  ╚═══════════════════════════════════════════════════════════╝

  WHY AUTO ANNOTATION:
  Manual annotation of 2250 images in LabelImg would take 4–6 hours.
  We tried LabelImg but it had repeated crashes on Windows (PyQt5 bug).
  We tried GroundingDINO but it had Windows compatibility issues.
  YOLO-World worked perfectly — already included in ultralytics.

  STEP 7 — Auto Annotate with YOLO-World
  ────────────────────────────────────────
  Command:   python scripts/AUTO_ANNOTATE.py

  What it does:
    → Loads YOLOv8s-world model (downloads ~50MB first time)
    → For each class folder, sets a text prompt describing that sign
      Example: "bump_ahead" → "speed bump warning sign"
    → Runs detection on every image
    → Saves YOLO format .txt label file next to each image
    → For images where no sign detected → saves fallback box
      (box covering 85% of image — still useful for training)

  Text prompts used per class:
    bump_ahead           → "speed bump warning sign"
    gap_in_median        → "gap in median road sign"
    go_slow              → "go slow road sign"
    narrow_bridge        → "narrow bridge warning sign"
    no_entry             → "no entry sign"
    no_overtaking        → "no overtaking sign"
    no_right_turn        → "no right turn sign"
    no_u_turn            → "no u turn sign"
    one_way              → "one way traffic sign"
    pedestrian_crossing  → "pedestrian crossing sign"
    petrol_pump_ahead    → "petrol pump fuel station sign"
    roundabout           → "roundabout sign"
    side_road_left       → "side road left sign"
    speed_limit          → "speed limit sign"
    traffic_light        → "traffic light signal"

  Our results:
    Auto-detected (tight boxes) : 1848 images  (82.1%)
    Fallback boxes (full image) :  402 images  (17.9%)
    Total labeled               : 2250 images  ✅

  YOLO label format (.txt file):
    Each line = one bounding box
    Format: class_id  x_center  y_center  width  height
    All values are normalized between 0 and 1
    Example:  0 0.523 0.412 0.156 0.203
              ↑ class 0 = bump_ahead

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 5 — DATASET ORGANIZATION                           ║
  ╚═══════════════════════════════════════════════════════════╝

  STEP 8 — Organize annotated data
  ──────────────────────────────────
  Command:   python scripts/STEP5_organize.py

  What it does:
    → Collects all images from 15 class folders
    → Collects all matching .txt label files
    → Copies everything into dataset/images/all/ and dataset/labels/all/
    → Reports any images missing labels

  Expected output:
    📁 bump_ahead:   Images: 150  Labels: 150  ✅
    ...all 15 classes...
    Total images: 2250  |  Total labels: 2250  |  Missing: 0

  STEP 9 — Split into Train / Val / Test
  ────────────────────────────────────────
  Command:   python scripts/STEP6_split.py

  What it does:
    → Randomly shuffles all 2250 images (seed=42 for reproducibility)
    → Splits into:
        Train  70% = 1575 images → model learns from these
        Val    20% =  450 images → model checks itself during training
        Test   10% =  225 images → final unseen evaluation
    → Copies images + labels into correct split folders

  Why this split:
    Train = the textbook the model studies
    Val   = practice test during studying (feedback during training)
    Test  = final exam on completely unseen data

  STEP 10 — Create YOLO Config File
  ───────────────────────────────────
  Command:   python scripts/STEP7_create_yaml.py

  What it does:
    → Creates data.yaml in project root
    → Contains absolute paths to train/val/test folders
    → Contains number of classes (nc: 15)
    → Contains all class names in correct order

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 6 — MODEL TRAINING                                 ║
  ╚═══════════════════════════════════════════════════════════╝

  STEP 11 — Train the Model
  ──────────────────────────
  Command:   python scripts/STEP8_train.py

  Model used:  YOLOv8s (small) — pretrained on COCO dataset
  Why YOLOv8s:
    → Good balance of speed and accuracy
    → Beginner friendly
    → Works on CPU (slower) and GPU (faster)
    → Detects AND classifies in one step

  What is transfer learning:
    The model already knows how to detect shapes, edges, colors
    from being trained on millions of COCO images.
    We only teach it the traffic sign specific features on top.
    This means we need much less data and training time.

  Training settings used:
    epochs       = 50       (full passes through training data)
    imgsz        = 640      (image resized to 640×640 pixels)
    batch        = 16       (images per step, use 8 for CPU)
    optimizer    = Adam     (best for small datasets)
    lr0          = 0.001    (starting learning rate)
    patience     = 15       (stop early if no improvement for 15 epochs)
    mosaic       = 1.0      (combines 4 images — helps small datasets)
    flipud       = 0.0      (no vertical flip — signs are not upside down)
    fliplr       = 0.5      (50% horizontal flip)

  What training output means:
    box_loss  → how accurately boxes are predicted (lower = better)
    cls_loss  → how accurately classes are predicted (lower = better)
    mAP50     → main accuracy score (higher = better, max = 1.0)

  Training time:
    With GPU → 30–60 minutes
    With CPU → 3–6 hours

  Output saved to:
    runs/traffic_signs/weights/best.pt   ← USE THIS FOR TESTING
    runs/traffic_signs/weights/last.pt
    runs/traffic_signs/results.csv
    runs/traffic_signs/results.png

  ╔═══════════════════════════════════════════════════════════╗
  ║  PHASE 7 — EVALUATION & TESTING                           ║
  ╚═══════════════════════════════════════════════════════════╝

  STEP 12 — Evaluate the Model
  ─────────────────────────────
  Command:   python scripts/STEP9_evaluate.py

  Metrics explained in simple terms:
    mAP50     → "Overall, how often does the model get it right?"
                Above 0.85 = Excellent
                0.70–0.85  = Good
                0.50–0.70  = Fair
                Below 0.50 = Poor

    Precision → "When model says it's a stop sign, how often is it right?"
                High = fewer false alarms

    Recall    → "Out of all real stop signs, how many did it find?"
                High = fewer missed detections

    F1-Score  → Combined score of precision + recall
                Best single number to judge model quality

  Output saved to:
    output_results/training_curves.png   ← loss and accuracy graphs

  STEP 13 — Test on Single Image
  ────────────────────────────────
  Before running: open STEP10_test_image.py
  Change IMAGE_PATH to any image from dataset/images/test/

  Command:   python scripts/STEP10_test_image.py

  What happens:
    → Loads trained model from runs/traffic_signs/weights/best.pt
    → Runs detection on your chosen image
    → Draws colored bounding boxes on detected signs
    → Shows label + confidence score on each box
    → Opens result in a window (press any key to close)
    → Saves result image to output_results/

  STEP 14 — Test on Video
  ────────────────────────
  Before running: open STEP11_test_video.py
  Change VIDEO_PATH to your video filename

  Command:   python scripts/STEP11_test_video.py

  Controls while video plays:
    Q     = Quit / stop
    SPACE = Pause / Resume
    S     = Save current frame as image

  Output:
    → Live window showing detections in real time
    → Annotated video saved to output_results/

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  QUICK REFERENCE — EXACT COMMAND ORDER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ONE TIME SETUP:
    pip install -r requirements.txt

  DATA PIPELINE:
    [manual]  Copy images → raw_data/images/
    [manual]  Copy videos → raw_data/videos/
    python scripts/STEP2_extract_frames.py
    python scripts/STEP3_clean_dataset.py
    [manual]  Sort images into 15 class folders in cleaned_images/
    python scripts/SMART_AUGMENT.py
    python scripts/AUTO_ANNOTATE.py

  DATASET PIPELINE:
    python scripts/STEP5_organize.py
    python scripts/STEP6_split.py
    python scripts/STEP7_create_yaml.py

  TRAINING:
    python scripts/STEP8_train.py

  EVALUATION & TESTING:
    python scripts/STEP9_evaluate.py
    python scripts/STEP10_test_image.py
    python scripts/STEP11_test_video.py

  CHECK PROGRESS ANYTIME:
    python scripts/CHECK_STATUS.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  COMMON ERRORS AND FIXES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ERROR: Folder is empty after running a script
  FIX:   Terminal was not opened inside traffic_sign_project/
         Close terminal → reopen VS Code inside project folder → try again

  ERROR: No module named 'cv2'
  FIX:   pip install opencv-python

  ERROR: No module named 'ultralytics'
  FIX:   pip install ultralytics

  ERROR: CUDA out of memory
  FIX:   Open STEP8_train.py → change batch=16 to batch=8

  ERROR: mAP50 stuck at 0.00 for many epochs
  FIX:   Check data.yaml paths are correct → rerun STEP7_create_yaml.py

  ERROR: Loss jumps to very high number during training
  FIX:   Open STEP8_train.py → change lr0=0.001 to lr0=0.0005

  ERROR: LabelImg crashes on Windows (TypeError: NoneType)
  FIX:   Use AUTO_ANNOTATE.py instead (YOLO-World auto-annotation)
         This is what we did in this project — no LabelImg needed

  ERROR: autodistill / groundingdino import error
  FIX:   pip uninstall autodistill autodistill-grounding-dino groundingdino -y
         Use AUTO_ANNOTATE.py with YOLO-World instead

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  DATASET STATISTICS (our project)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Original images collected    :   ~60  (mix of photos + video frames)
  After cleaning               :   ~55  (blurry/dark removed)
  After augmentation           :  2250  (150 per class × 15 classes)
  Auto-annotated (tight boxes) :  1848  (82.1%)
  Fallback boxes (full image)  :   402  (17.9%)
  Total labeled images         :  2250  (100%)

  Final split:
    Train : 1575 images  (70%)
    Val   :  450 images  (20%)
    Test  :  225 images  (10%)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  HOW TO IMPROVE RESULTS AFTER TRAINING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  If mAP50 is below 0.65:
    → Collect more original images (30+ per class is ideal)
    → Download public dataset from kaggle.com
      Search: "indian traffic sign detection yolo"
    → Manually annotate the 402 fallback-box images in makesense.ai

  If training is too slow:
    → Use Google Colab (free GPU)
    → Upload your dataset folder → run STEP8_train.py there

  If model misses signs in real images:
    → Lower confidence threshold in STEP10/STEP11 scripts
      Change: CONFIDENCE = 0.5  →  CONFIDENCE = 0.3

  If model shows too many false detections:
    → Raise confidence threshold
      Change: CONFIDENCE = 0.5  →  CONFIDENCE = 0.7

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━