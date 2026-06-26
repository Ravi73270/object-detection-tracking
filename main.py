"""
main.py — Object Detection & Tracking Pipeline
CodeAlpha Internship | Task 4
Author  : Ravi Sahu
GitHub  : github.com/Ravi73270
Email   : ravisahu2613@gmail.com

Pipeline:
  Video Input (OpenCV) → YOLOv8 Detection → SORT Tracking → Annotated Output
"""

import cv2
import time
import sys
import os
import numpy as np

# Add project root to path so imports work cleanly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from models.detector import YOLODetector
from utils.sort_tracker import Sort
from utils.drawing import draw_tracked_objects, draw_hud
from utils.colors import get_class_name


# ──────────────────────────────────────────────────────────────
#  HELPER: FPS Calculator (rolling average over last N frames)
# ──────────────────────────────────────────────────────────────
class FPSCounter:
    def __init__(self, window=30):
        self.window = window
        self.timestamps = []

    def tick(self):
        self.timestamps.append(time.time())
        if len(self.timestamps) > self.window:
            self.timestamps.pop(0)

    def fps(self):
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0


# ──────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  CodeAlpha Task 4 — Object Detection & Tracking")
    print("=" * 60)

    # ── 1. Open video source ──────────────────────────────────
    source = config.VIDEO_SOURCE
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    source_label = f"Webcam ({source})" if isinstance(source, int) else os.path.basename(source)
    print(f"[Input]  Source : {source_label}")
    print(f"[Input]  Size   : {frame_w}x{frame_h}  |  FPS: {src_fps:.1f}")

    # ── 2. Video writer (optional) ────────────────────────────
    writer = None
    if config.SAVE_VIDEO:
        os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out_w, out_h = (
            config.DISPLAY_RESOLUTION if config.DISPLAY_RESOLUTION else (frame_w, frame_h)
        )
        writer = cv2.VideoWriter(
            config.OUTPUT_VIDEO_PATH, fourcc, src_fps, (out_w, out_h)
        )
        print(f"[Output] Saving to: {config.OUTPUT_VIDEO_PATH}")

    # ── 3. Load YOLOv8 Detector ───────────────────────────────
    detector = YOLODetector(
        model_path=config.MODEL_PATH,
        conf_thresh=config.CONF_THRESHOLD,
        classes=config.FILTER_CLASSES,
        device=config.DEVICE,
    )

    # ── 4. Init SORT Tracker ──────────────────────────────────
    tracker = Sort(
        max_age=config.SORT_MAX_AGE,
        min_hits=config.SORT_MIN_HITS,
        iou_threshold=config.SORT_IOU_THRESHOLD,
    )
    print("[Tracker] SORT tracker initialized ✓")
    print()
    print("Press  Q  to quit  |  S  to save screenshot  |  P  to pause")
    print("-" * 60)

    fps_counter = FPSCounter(window=30)
    frame_num = 0
    paused = False

    # class_map: track_id → (class_name, confidence)
    # Updated each frame using nearest-detection heuristic
    class_map: dict = {}

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[Info] End of video / stream.")
                break
            frame_num += 1

            # ── 5. Resize if configured ───────────────────────
            if config.DISPLAY_RESOLUTION:
                frame = cv2.resize(frame, config.DISPLAY_RESOLUTION)

            # ── 6. Detect objects ─────────────────────────────
            detections, class_ids = detector.detect(frame)

            # ── 7. Update tracker ─────────────────────────────
            tracks = tracker.update(detections)   # (M, 5) [x1,y1,x2,y2,id]

            # ── 8. Build class_map for this frame ─────────────
            #  Simple strategy: assign class of the detection with highest
            #  IoU overlap to each confirmed track.
            if len(detections) > 0 and len(tracks) > 0:
                for track in tracks:
                    tx1, ty1, tx2, ty2, tid = track
                    tid = int(tid)
                    best_iou, best_idx = 0.0, -1
                    for di, det in enumerate(detections):
                        dx1, dy1, dx2, dy2 = det[:4]
                        inter_x1 = max(tx1, dx1)
                        inter_y1 = max(ty1, dy1)
                        inter_x2 = min(tx2, dx2)
                        inter_y2 = min(ty2, dy2)
                        iw = max(0, inter_x2 - inter_x1)
                        ih = max(0, inter_y2 - inter_y1)
                        inter = iw * ih
                        union = (
                            (tx2 - tx1) * (ty2 - ty1)
                            + (dx2 - dx1) * (dy2 - dy1)
                            - inter
                        )
                        iou = inter / union if union > 0 else 0
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = di
                    if best_idx >= 0:
                        cname = get_class_name(class_ids[best_idx])
                        cconf = float(detections[best_idx, 4])
                        class_map[tid] = (cname, cconf)

            # ── 9. Draw bounding boxes + labels ───────────────
            frame = draw_tracked_objects(frame, tracks, class_map)

            # ── 10. Draw HUD ──────────────────────────────────
            fps_counter.tick()
            frame = draw_hud(
                frame,
                frame_num,
                fps_counter.fps(),
                len(tracks),
                source_label,
            )

            # ── 11. Write to output video ─────────────────────
            if writer:
                writer.write(frame)

        # ── 12. Display ───────────────────────────────────────
        if config.SHOW_WINDOW:
            cv2.imshow(config.WINDOW_NAME, frame)

        # ── 13. Keyboard controls ─────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:          # Q or ESC → quit
            print("[Info] Quit by user.")
            break
        elif key == ord("s"):                      # S → screenshot
            os.makedirs("output", exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = f"output/screenshot_{ts}.png"
            cv2.imwrite(path, frame)
            print(f"[Screenshot] Saved → {path}")
        elif key == ord("p"):                      # P → pause/resume
            paused = not paused
            state = "PAUSED" if paused else "RESUMED"
            print(f"[Info] {state}")

    # ── Cleanup ───────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("\n[Done] Pipeline finished.")
    if config.SAVE_VIDEO:
        print(f"[Done] Output saved → {config.OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
