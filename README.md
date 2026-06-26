# 🎯 Real-Time Object Detection & Tracking

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-green?style=for-the-badge&logo=opencv)
![SORT](https://img.shields.io/badge/Tracker-SORT-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)

> **CodeAlpha Internship — AI Track | Task 4**
> A production-ready real-time multi-object detection and tracking pipeline using YOLOv8 + SORT algorithm with OpenCV.

---

## 📌 Overview

This project builds a complete **end-to-end real-time video intelligence pipeline** that can detect and track multiple objects simultaneously from a webcam or any video file. Each detected object is assigned a **unique persistent tracking ID** that stays consistent across frames — even when objects temporarily disappear or overlap.

The system is modular, configurable, and extensible — all settings are centralized in `config.py` so you can tune the pipeline without touching core logic.

---

## ✨ Features

- ✅ **Real-time object detection** using YOLOv8 (pre-trained on 80 COCO classes)
- ✅ **Multi-object tracking** with SORT algorithm (Kalman Filter + Hungarian Algorithm)
- ✅ **Persistent Track IDs** — each object keeps its ID across frames
- ✅ **Unique color per Track ID** — visually distinguish every tracked object
- ✅ **Live HUD overlay** — shows Source, Frame Number, FPS, Object Count
- ✅ **Webcam support** — plug and play real-time detection
- ✅ **Video file support** — run on any `.mp4`, `.avi`, `.mov` file
- ✅ **Save output video** — annotated video saved automatically to `output/`
- ✅ **Screenshot capture** — press `S` to save any frame instantly
- ✅ **Pause/Resume** — press `P` to freeze the stream
- ✅ **Class filtering** — detect only specific object types (e.g. only people + cars)
- ✅ **Confidence threshold** — filter out low-confidence detections
- ✅ **Multiple YOLO model sizes** — swap between nano/small/medium/large
- ✅ **GPU support** — set `DEVICE=cuda` for faster inference
- ✅ **Fully modular codebase** — detector, tracker, drawing all separated

---

## 🗂️ Folder Structure

```
object-detection-tracking/
│
├── main.py                  ← Core pipeline (detect → track → display → save)
├── config.py                ← Central config — all settings in one place
├── run_webcam.py            ← Quick launcher for live webcam mode
├── run_on_video.py          ← Launcher for video file mode
├── requirements.txt         ← All Python dependencies
├── .gitignore               ← Git ignore rules
├── README.md                ← Project documentation
│
├── models/
│   ├── __init__.py
│   └── detector.py          ← YOLOv8 wrapper class (detection logic)
│
├── utils/
│   ├── __init__.py
│   ├── sort_tracker.py      ← Full SORT implementation (Kalman + IoU + Hungarian)
│   ├── drawing.py           ← Bounding boxes, labels, HUD rendering
│   └── colors.py            ← Consistent per-ID colors + COCO class name lookup
│
├── assets/                  ← Place your input video files here
│   └── (your_video.mp4)
│
└── output/                  ← Auto-generated output files
    ├── output_tracked.avi   ← Saved annotated video
    └── screenshot_*.png     ← Saved screenshots
```

---

## 🧠 System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     VIDEO INPUT LAYER                            │
│         Webcam (cv2.VideoCapture(0)) / Video File                │
└─────────────────────────┬────────────────────────────────────────┘
                          │ Raw BGR Frame
                          ▼
┌──────────────────────────────────────────────────────────────────┐
│                   DETECTION LAYER (YOLOv8)                       │
│   Input : BGR Frame                                              │
│   Output: [x1, y1, x2, y2, confidence, class_id] per object     │
│   Model : yolov8n.pt (auto-downloaded, ~6MB)                     │
└─────────────────────────┬────────────────────────────────────────┘
                          │ Detection Array (N x 5)
                          ▼
┌──────────────────────────────────────────────────────────────────┐
│                   TRACKING LAYER (SORT)                          │
│   Kalman Filter  → Predicts next position of each track          │
│   IoU Matrix     → Measures overlap between detections & tracks  │
│   Hungarian Algo → Optimally assigns detections to tracks        │
│   Output: [x1, y1, x2, y2, track_id] per confirmed object       │
└─────────────────────────┬────────────────────────────────────────┘
                          │ Tracked Objects (M x 5)
                          ▼
┌──────────────────────────────────────────────────────────────────┐
│                 VISUALIZATION LAYER                              │
│   • Colored bounding box per Track ID                            │
│   • Label: "ID:3 person 87%"                                     │
│   • HUD: Source | Frame | FPS | Object Count                     │
│   • Bottom bar: keyboard controls                                │
└─────────────────────────┬────────────────────────────────────────┘
                          │
                ┌─────────┴──────────┐
                ▼                    ▼
         Display Window        Save to output/
         (cv2.imshow)         output_tracked.avi
```

---

## 🔬 How SORT Tracking Works

SORT (**Simple Online and Realtime Tracking**) uses two core concepts:

### 1. Kalman Filter
Each tracked object maintains a **Kalman Filter** that models its motion state as:
```
State Vector: [cx, cy, area, aspect_ratio, vx, vy, v_area]
```
- `cx, cy` → center position
- `area` → bounding box area
- `vx, vy` → velocity (learned from motion history)

Between frames, the Kalman Filter **predicts** where each object will be — even before the next detection arrives.

### 2. Hungarian Algorithm (IoU Matching)
When new detections arrive, SORT computes an **IoU matrix** between all predictions and all detections, then uses the **Hungarian Algorithm** to find the globally optimal assignment — minimizing total mismatch cost.

### 3. Track Lifecycle
```
Detection appears  →  New track created (unconfirmed)
Track confirmed    →  min_hits detections matched (shown on screen)
Track lost         →  No match found, kept alive for max_age frames
Track deleted      →  Exceeded max_age without a match
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.11 (recommended)
- Webcam (for live mode) or a `.mp4`/`.avi` video file
- Windows / Linux / macOS

### Step 1 — Clone the Repository
```bash
git clone https://github.com/Ravi73270/object-detection-tracking.git
cd object-detection-tracking
```

### Step 2 — Create Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Verify Installation
```bash
python -c "import cv2, ultralytics, filterpy, scipy; print('All dependencies OK!')"
```

> ✅ `yolov8n.pt` (~6MB) downloads **automatically** on first run — no manual setup needed!

---

## ▶️ Running the Pipeline

### 🔴 Mode 1 — Live Webcam
```bash
python run_webcam.py
```

### 📹 Mode 2 — Video File
```bash
python run_on_video.py --video assets/sample.mp4
```

### 🎛️ Mode 3 — Advanced Options

```bash
# Use a more accurate model
python run_webcam.py --model yolov8s.pt

# Higher confidence threshold (fewer false positives)
python run_webcam.py --conf 0.6

# Detect ONLY people (class 0) and cars (class 2)
python run_webcam.py --classes 0 2

# Run on video file without saving output
python run_on_video.py --video assets/sample.mp4 --no-save

# Use GPU (if CUDA available)
# Set DEVICE = "cuda" in config.py
```

### 🧪 Mode 4 — Direct Pipeline
```bash
python main.py
```
Uses settings directly from `config.py`.

---

## ⌨️ Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit the application |
| `S` | Save screenshot → `output/screenshot_TIMESTAMP.png` |
| `P` | Pause / Resume video |

---

## ⚙️ Configuration Reference (`config.py`)

### Video Source
| Parameter | Default | Description |
|-----------|---------|-------------|
| `VIDEO_SOURCE` | `0` | `0` = default webcam, `1` = second camera, or `"path/to/video.mp4"` |

### Detection
| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_PATH` | `yolov8n.pt` | Model size: `n`=nano, `s`=small, `m`=medium, `l`=large, `x`=xlarge |
| `CONF_THRESHOLD` | `0.40` | Minimum confidence to keep a detection (0.0–1.0) |
| `FILTER_CLASSES` | `None` | List of COCO class IDs to detect. `None` = all 80 classes |
| `DEVICE` | `cpu` | Inference device: `cpu`, `cuda`, or `mps` (Apple Silicon) |

### Tracking
| Parameter | Default | Description |
|-----------|---------|-------------|
| `SORT_MAX_AGE` | `5` | Frames to keep a track alive without a matching detection |
| `SORT_MIN_HITS` | `2` | Minimum detections before a track is shown on screen |
| `SORT_IOU_THRESHOLD` | `0.3` | Minimum IoU overlap to match a detection to a track |

### Output
| Parameter | Default | Description |
|-----------|---------|-------------|
| `SHOW_WINDOW` | `True` | Show live annotated window |
| `SAVE_VIDEO` | `True` | Save annotated output video |
| `OUTPUT_VIDEO_PATH` | `output/output_tracked.avi` | Output video file path |
| `DISPLAY_RESOLUTION` | `None` | Resize output e.g. `(1280, 720)`. `None` = original size |

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `ultralytics` | YOLOv8 object detection model |
| `opencv-python` | Video capture, frame processing, display |
| `filterpy` | Kalman Filter implementation for SORT |
| `scipy` | Hungarian Algorithm (linear_sum_assignment) |
| `numpy` | Array and matrix operations |
| `Pillow` | Image utilities |

---

## 🎯 Supported COCO Classes (80 Total)

| Category | Classes |
|----------|---------|
| 👤 People | person |
| 🚗 Vehicles | bicycle, car, motorcycle, airplane, bus, train, truck, boat |
| 🚦 Traffic | traffic light, fire hydrant, stop sign, parking meter |
| 🐾 Animals | bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe |
| 🍎 Food | banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake |
| 🪑 Furniture | chair, couch, bed, dining table, toilet, potted plant |
| 💻 Electronics | tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven |
| 🎒 Accessories | backpack, umbrella, handbag, tie, suitcase |
| ⚽ Sports | frisbee, skis, snowboard, sports ball, kite, baseball bat, skateboard, surfboard |
| 🍽️ Kitchen | bottle, wine glass, cup, fork, knife, spoon, bowl, sink, refrigerator |
| 📚 Misc | book, clock, vase, scissors, teddy bear, hair drier, toothbrush |

---

## 📁 Output Files

After running the pipeline:

```
output/
├── output_tracked.avi          ← Full annotated video
└── screenshot_20260626_103045.png  ← Screenshots (press S)
```

Each frame shows:
- **Colored bounding box** — unique color per Track ID
- **Label** — `ID:3 person 87%`
- **Top HUD** — `Source | Frame: 142 | FPS: 28.3 | Objects: 4`
- **Bottom bar** — keyboard control hints

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| Webcam not opening | Change `VIDEO_SOURCE = 1` in config.py |
| Low FPS | Use `yolov8n.pt` (nano) or set `DEVICE = "cuda"` |
| Too many false detections | Increase `CONF_THRESHOLD` to `0.6` |
| Track IDs changing too fast | Increase `SORT_MAX_AGE` to `10` |
| Only want to detect people | Set `FILTER_CLASSES = [0]` |
| NumPy build error | Use Python 3.11, not 3.13/3.14 |

---

## 🚀 Model Size Comparison

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| `yolov8n.pt` | 6 MB | ⚡⚡⚡ Fastest | ⭐⭐ | CPU, real-time |
| `yolov8s.pt` | 22 MB | ⚡⚡ Fast | ⭐⭐⭐ | Balanced |
| `yolov8m.pt` | 50 MB | ⚡ Medium | ⭐⭐⭐⭐ | GPU recommended |
| `yolov8l.pt` | 84 MB | 🐢 Slow | ⭐⭐⭐⭐⭐ | High accuracy |

---

## 👨‍💻 Author

**Ravi Sahu**
B.Tech CSE | Bhilai Institute of Technology, Durg

📧 ravisahu2613@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/ravi-525b98230)
🐙 [GitHub](https://github.com/Ravi73270)

---

## 🏢 CodeAlpha Internship Tasks

| Task | Project | Description |
|------|---------|-------------|
| Task 1 | LinguaShift | Language Translation Web App |
| Task 2 | FAQ Chatbot | NLP-based FAQ Chatbot with Flask |
| Task 3 | AI Music Generation | LSTM + PyTorch Music Generator |
| **Task 4** | **Object Detection & Tracking** | **YOLOv8 + SORT Real-time Pipeline** |

---

## 📄 License

This project is licensed under the MIT License.