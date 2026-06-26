"""
config.py — Central configuration for Object Detection & Tracking pipeline.
Edit these values to tune the system without touching main code.
"""

# ─────────────────────────────────────────
#  VIDEO SOURCE
# ─────────────────────────────────────────
# 0 = webcam (default), 1 = second camera
# Or set to a video file path: "assets/sample.mp4"
VIDEO_SOURCE = 0

# ─────────────────────────────────────────
#  YOLO MODEL
# ─────────────────────────────────────────
# Options (auto-downloaded on first run):
#   yolov8n.pt  → Nano   (fastest, less accurate)
#   yolov8s.pt  → Small
#   yolov8m.pt  → Medium
#   yolov8l.pt  → Large
#   yolov8x.pt  → XLarge (slowest, most accurate)
MODEL_PATH = "yolov8n.pt"

# Minimum detection confidence (0.0 – 1.0)
CONF_THRESHOLD = 0.40

# COCO class IDs to detect (None = detect all 80 classes)
# Example: detect only person(0) and car(2): FILTER_CLASSES = [0, 2]
FILTER_CLASSES = None

# Inference device: "cpu" | "cuda" | "mps" (Apple Silicon)
DEVICE = "cpu"

# ─────────────────────────────────────────
#  SORT TRACKER
# ─────────────────────────────────────────
# Max frames to keep a track alive without a detection match
SORT_MAX_AGE = 5

# Minimum hits before a track is considered confirmed
SORT_MIN_HITS = 2

# IoU threshold for matching detections to tracks
SORT_IOU_THRESHOLD = 0.3

# ─────────────────────────────────────────
#  DISPLAY / OUTPUT
# ─────────────────────────────────────────
# Show the output window
SHOW_WINDOW = True

# Save annotated output video (saved to output/ folder)
SAVE_VIDEO = True
OUTPUT_VIDEO_PATH = "output/output_tracked.avi"

# Target display resolution (width, height) — None = use original
DISPLAY_RESOLUTION = None   # e.g. (1280, 720)

# Window name
WINDOW_NAME = "Object Detection & Tracking — CodeAlpha Task 4"
