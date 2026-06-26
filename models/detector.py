"""
YOLOv8 Object Detector wrapper using Ultralytics.
Downloads yolov8n.pt automatically on first run.
"""

import numpy as np
from ultralytics import YOLO


class YOLODetector:
    """
    Wraps YOLOv8 for per-frame object detection.

    Args:
        model_path  : path to .pt weights (e.g. 'yolov8n.pt' — auto-downloaded)
        conf_thresh : minimum confidence threshold (0–1)
        classes     : list of COCO class IDs to detect (None = all)
        device      : 'cpu', 'cuda', or 'mps'
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_thresh: float = 0.40,
        classes: list = None,
        device: str = "cpu",
    ):
        print(f"[Detector] Loading model: {model_path} on device={device}")
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.classes = classes
        self.device = device
        print("[Detector] Model ready ✓")

    def detect(self, frame: np.ndarray):
        """
        Run detection on a single BGR frame.

        Returns:
            detections : np.ndarray (N, 5)  → [x1, y1, x2, y2, confidence]
            class_ids  : list of int         → COCO class IDs per detection
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )

        detections = []
        class_ids = []

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                detections.append([x1, y1, x2, y2, conf])
                class_ids.append(cls_id)

        if detections:
            return np.array(detections, dtype=np.float32), class_ids
        else:
            return np.empty((0, 5), dtype=np.float32), []
