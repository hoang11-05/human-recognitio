"""
Multi-Camera Person Re-Identification System
=============================================
- YOLOv5 detects persons in each camera stream
- OSNet or SBS model extracts appearance embeddings
- Compares against registered gallery (regis/ folder)
- Displays bounding boxes with matched name or "Unknown"

Config: edit the variables below (SIMILARITY_THRESHOLD, REID_MODEL, CAMERA_SOURCES).
"""

import os
import sys
import time
import threading
from pathlib import Path

import cv2
import numpy as np

# ── Import modules ──────────────────────────────────────────────────────────
from detect_person import PersonDetector
from OSNet_model import ONNXReIDModel
from SBS_model import SBSReIDModel

# ============================================================================
#                              CONFIGURATION
# ============================================================================

# Cosine distance threshold: < threshold → matched (same person)
SIMILARITY_THRESHOLD = 0.35

# Re-ID model: "osnet" or "sbs"
REID_MODEL = "sbs"

# Model file paths
OSNET_ONNX = "osnet_ain_x1_0_msmt17.onnx"
SBS_ONNX   = "msmt_sbs_R50-ibn.onnx"
YOLO_ONNX  = "yolov5n.onnx"

# Camera RTSP sources (replace with your RTSP URLs or use "0" for webcam)
CAMERA_SOURCES = [
    "rtsp://swadmin:234567cn@117.2.126.196:554/stream1",  # webcam — replace with "rtsp://user:pass@ip:port/stream"
    # "rtsp://admin:123456@192.168.1.100:554/stream1",
    # "rtsp://admin:123456@192.168.1.101:554/stream1",
]

# Registration image folder (filename without extension = person name)
REGIS_DIR = "regis"

# Inference device: "cpu" or "cuda"
DEVICE = "cpu"

# Visual settings
BBOX_COLOR_KNOWN   = (0, 255, 0)   # Green
BBOX_COLOR_UNKNOWN = (0, 0, 255)   # Red
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Screen resolution for auto-arranging camera windows
SCREEN_WIDTH  = 1920
SCREEN_HEIGHT = 1080

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
MAX_FPS=5  # Max processing FPS per camera (set to 0 for no limit)
# ============================================================================
#                           GALLERY LOADING
# ============================================================================

def load_gallery(reid_model, regis_dir: str):
    """
    Load registration images from regis_dir.
    Filename (without extension) is used as the person's name.
    Returns:
        names:    list of str
        features: np.ndarray shape (N, D)
    """
    names = []
    features = []
    regis_path = Path(regis_dir)

    if not regis_path.exists():
        print(f"[WARN] Registration directory '{regis_dir}' not found. No gallery loaded.")
        return names, np.empty((0, 512), dtype=np.float32)

    for img_file in sorted(regis_path.iterdir()):
        if img_file.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        img = cv2.imread(str(img_file))
        if img is None:
            print(f"[WARN] Cannot read {img_file}, skipping.")
            continue

        feat = reid_model.extract(img)
        person_name = img_file.stem  # filename without extension
        names.append(person_name)
        features.append(feat)
        print(f"  [Gallery] Registered: {person_name}")

    if features:
        features = np.stack(features, axis=0)
    else:
        features = np.empty((0, 512), dtype=np.float32)

    print(f"[INFO] Gallery loaded: {len(names)} person(s)")
    return names, features


# ============================================================================
#                           MATCHING LOGIC
# ============================================================================

def match_person(query_feat: np.ndarray, gallery_feats: np.ndarray,
                 gallery_names: list, threshold: float):
    """
    Match a query feature against the gallery.
    Returns (name, cosine_distance) or ("Unknown", best_distance).
    """
    if len(gallery_names) == 0:
        return "Unknown", 999.0

    # Cosine similarity (features are L2-normalized)
    similarities = gallery_feats @ query_feat  # (N,)
    distances = 1.0 - similarities             # cosine distances

    best_idx = int(np.argmin(distances))
    best_dist = float(distances[best_idx])

    if best_dist < threshold:
        return gallery_names[best_idx], best_dist
    return "Unknown", best_dist


# ============================================================================
#                          VISUALIZATION
# ============================================================================

def draw_result(frame, x1, y1, x2, y2, label: str, conf: float, is_known: bool):
    """Draw bounding box + label on frame."""
    color = BBOX_COLOR_KNOWN if is_known else BBOX_COLOR_UNKNOWN
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"{label} ({conf:.2f})" if is_known else label
    (tw, th), baseline = cv2.getTextSize(text, FONT, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 4), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


# ============================================================================
#                         CAMERA THREAD WORKER
# ============================================================================

# Shared dict: cam_idx → latest processed frame (thread-safe via GIL for dict assignment)
_latest_frames = {}
_stop_event = threading.Event()


def camera_worker(cam_idx: int, source, detector, reid, gallery_names, gallery_feats):
    """Thread worker: capture → detect → re-id → draw, store result frame."""
    src = int(source) if str(source).isnumeric() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[WARN] Camera {cam_idx}: cannot open {source}")
        return

    print(f"[INFO] Camera {cam_idx} started: {source}")
    last_process_time = 0
    while not _stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            # Retry on RTSP hiccup
            cap.release()
            cap = cv2.VideoCapture(src)
            continue

        now = time.time()
        if MAX_FPS > 0 and (now - last_process_time) < (1.0 / MAX_FPS):
            # Skip inference but still push frame so display stays live
            _latest_frames[cam_idx] = frame
            continue
        last_process_time = now

        # Detect persons
        detections = detector.detect(frame)
        crops = detector.crop_persons(frame, detections)

        # Re-ID only triggered when at least one person is detected
        if crops:
            for crop_img, det in crops:
                x1, y1, x2, y2, det_conf = det
                feat = reid.extract(crop_img)
                name, dist = match_person(feat, gallery_feats, gallery_names,
                                          SIMILARITY_THRESHOLD)
                is_known = (name != "Unknown")
                draw_result(frame, x1, y1, x2, y2, name, 1.0 - dist, is_known)

        # Store latest processed frame for display
        _latest_frames[cam_idx] = frame

    cap.release()
    print(f"[INFO] Camera {cam_idx} stopped.")


# ============================================================================
#                              MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("  Multi-Camera Person Re-ID System")
    print("=" * 60)

    # ── Load Re-ID model ────────────────────────────────────────────────────
    print(f"\n[INFO] Loading Re-ID model: {REID_MODEL.upper()}")
    if REID_MODEL == "osnet":
        reid = ONNXReIDModel(OSNET_ONNX, device=DEVICE)
    elif REID_MODEL == "sbs":
        reid = SBSReIDModel(SBS_ONNX, device=DEVICE)
    else:
        print(f"[ERROR] Unknown REID_MODEL='{REID_MODEL}'. Use 'osnet' or 'sbs'.")
        sys.exit(1)

    # ── Load YOLOv5 detector ────────────────────────────────────────────────
    print(f"\n[INFO] Loading YOLOv5 detector: {YOLO_ONNX}")
    detector = PersonDetector(weights=YOLO_ONNX)

    # ── Load gallery ────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading gallery from '{REGIS_DIR}/'")
    gallery_names, gallery_feats = load_gallery(reid, REGIS_DIR)

    # ── Launch one thread per camera ────────────────────────────────────────
    threads = []
    for i, src in enumerate(CAMERA_SOURCES):
        t = threading.Thread(
            target=camera_worker,
            args=(i, src, detector, reid, gallery_names, gallery_feats),
            daemon=True,
        )
        t.start()
        threads.append(t)

    if not threads:
        print("[ERROR] No cameras configured. Exiting.")
        sys.exit(1)

    print(f"\n[INFO] {len(threads)} camera thread(s) launched. Press 'q' to quit.\n")

    # ── Compute grid layout for windows ──────────────────────────────────────
    import math
    n_cams = len(CAMERA_SOURCES)
    cols = math.ceil(math.sqrt(n_cams))
    rows = math.ceil(n_cams / cols)
    win_w = SCREEN_WIDTH  // cols
    win_h = SCREEN_HEIGHT // rows
    print(f"[INFO] Grid layout: {cols}x{rows}, each window {win_w}x{win_h}")

    # Pre-create and position windows
    for i in range(n_cams):
        name = f"Camera {i}"
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, win_w, win_h)
        x = (i % cols) * win_w
        y = (i // cols) * win_h
        cv2.moveWindow(name, x, y)

    # ── Display loop (must run on main thread for cv2.imshow) ───────────────
    while not _stop_event.is_set():
        for cam_idx in list(_latest_frames.keys()):
            frame = _latest_frames.get(cam_idx)
            if frame is not None:
                cv2.imshow(f"Camera {cam_idx}", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            _stop_event.set()
            break

    # ── Cleanup ─────────────────────────────────────────────────────────────
    _stop_event.set()
    for t in threads:
        t.join(timeout=3)
    cv2.destroyAllWindows()
    print("[INFO] System stopped.")


if __name__ == "__main__":
    main()
