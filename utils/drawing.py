import cv2
from utils.colors import get_color_for_id

def draw_tracked_objects(frame, tracks, class_map):
    for track in tracks:
        x1, y1, x2, y2, track_id = track
        x1, y1, x2, y2, track_id = int(x1), int(y1), int(x2), int(y2), int(track_id)
        color = get_color_for_id(track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        class_name, conf = class_map.get(track_id, ("object", 0.0))
        label = f"ID:{track_id} {class_name} {conf:.0%}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(y1, text_h + 4)
        cv2.rectangle(frame, (x1, label_y - text_h - baseline - 2), (x1 + text_w + 4, label_y + 2), color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 2, label_y - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

def draw_hud(frame, frame_num, fps, obj_count, source_label):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    hud_text = f"  Source: {source_label}   Frame: {frame_num}   FPS: {fps:.1f}   Objects: {obj_count}"
    cv2.putText(frame, hud_text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 230, 120), 2, cv2.LINE_AA)
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 30), (w, h), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay2, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, "  Press Q to quit  |  S to save screenshot  |  P to pause", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1, cv2.LINE_AA)
    return frame