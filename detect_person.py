"""
YOLOv5 ONNX - Person Detection
Usage:
    python detect_person.py --source image.jpg
    python detect_person.py --source video.mp4
    python detect_person.py --source 0              # webcam
    python detect_person.py --source images_folder/
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# COCO class index for 'person'
PERSON_CLASS_ID = 0

IMG_FORMATS = {"bmp", "jpg", "jpeg", "png", "tif", "tiff", "webp"}
VID_FORMATS = {"mp4", "avi", "mov", "mkv", "wmv", "flv", "m4v", "mpeg", "mpg"}


# ────────────────────────────── Pre/Post-processing ───────────────────────────

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize + pad image while preserving aspect ratio."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right  = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def preprocess(bgr_img, input_size=640):
    img, ratio, pad = letterbox(bgr_img, new_shape=(input_size, input_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0          # [0,255] → [0,1]
    img = np.transpose(img, (2, 0, 1))            # HWC → CHW
    img = np.expand_dims(img, 0)                  # CHW → NCHW
    return img, ratio, pad


def postprocess(pred, ratio, pad, conf_thres=0.25, iou_thres=0.45):
    """
    pred : (25200, 85) — squeezed ONNX output.
    Returns list of [x1, y1, x2, y2, conf] in original image coords.
    """
    # Squeeze any remaining batch/extra dims → (25200, 85)
    while pred.ndim > 2:
        pred = pred[0]

    obj_conf = pred[:, 4]
    cls_conf = pred[:, 5 + PERSON_CLASS_ID]   # person-only score
    score    = obj_conf * cls_conf

    # Filter by confidence
    mask  = score > conf_thres
    pred  = pred[mask]
    score = score[mask]

    if len(pred) == 0:
        return []

    # xywh → xyxy (copy to avoid mutating pred)
    boxes = pred[:, :4].copy()
    boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2  # x1 = cx - w/2
    boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2  # y1 = cy - h/2
    boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2  # x2 = cx + w/2
    boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2  # y2 = cy + h/2

    # NMS
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(), score.tolist(), conf_thres, iou_thres
    )
    if isinstance(indices, np.ndarray):
        indices = indices.flatten().tolist()

    results = []
    for i in indices:
        x1, y1, x2, y2 = boxes[i]
        # Remove letterbox padding and scale back to original image size
        x1 = (x1 - pad[0]) / ratio
        y1 = (y1 - pad[1]) / ratio
        x2 = (x2 - pad[0]) / ratio
        y2 = (y2 - pad[1]) / ratio
        results.append([x1, y1, x2, y2, float(score[i])])

    return results


# ────────────────────────────── Drawing ──────────────────────────────────────

def draw_boxes(img, detections):
    for x1, y1, x2, y2, conf in detections:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"person {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(img, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ────────────────────────────── Inference session ────────────────────────────

def load_model(weights: str):
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if ort.get_device() == "GPU"
        else ["CPUExecutionProvider"]
    )

    # Session options — slightly more threads for full-frame detection, still memory-aware
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")

    session = ort.InferenceSession(weights, sess_options=sess_options, providers=providers)
    input_name = session.get_inputs()[0].name
    return session, input_name


class PersonDetector:
    """Wrapper class for YOLOv5 ONNX person detection (module-friendly API)."""

    def __init__(self, weights: str = "yolov5m.onnx", input_size: int = 640,
                 conf_thres: float = 0.40, iou_thres: float = 0.45):
        self.session, self.input_name = load_model(weights)
        self.input_size = input_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def detect(self, frame: np.ndarray):
        """
        Detect persons in a BGR frame.
        Returns list of [x1, y1, x2, y2, conf] in original image coords.
        """
        blob, ratio, pad = preprocess(frame, self.input_size)
        pred = self.session.run(None, {self.input_name: blob})[0].squeeze(0)
        return postprocess(pred, ratio, pad, self.conf_thres, self.iou_thres)

    def crop_persons(self, frame: np.ndarray, detections=None):
        """
        Detect and crop person regions from frame.
        Returns list of (crop_bgr, [x1,y1,x2,y2,conf]).
        """
        if detections is None:
            detections = self.detect(frame)
        h, w = frame.shape[:2]
        crops = []
        for det in detections:
            x1, y1, x2, y2, conf = det
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            if x2 > x1 and y2 > y1:
                crops.append((frame[y1:y2, x1:x2].copy(), det))
        return crops


# ────────────────────────────── Source helpers ───────────────────────────────

def is_image(path: str) -> bool:
    return Path(path).suffix.lstrip(".").lower() in IMG_FORMATS


def is_video(path: str) -> bool:
    return Path(path).suffix.lstrip(".").lower() in VID_FORMATS


# ────────────────────────────── Main run ─────────────────────────────────────

def run(
    weights="yolov5m.onnx",
    source="0",
    input_size=640,
    conf_thres=0.40,
    iou_thres=0.45,
    save_dir="runs/detect",
    nosave=False,
    view=False,
):
    session, input_name = load_model(weights)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    source = str(source)
    webcam = source.isnumeric()

    # ── Webcam ──
    if webcam:
        cap = cv2.VideoCapture(int(source))
        assert cap.isOpened(), f"Cannot open webcam {source}"
        print(f"[INFO] Streaming webcam {source} — press 'q' to quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            blob, ratio, pad = preprocess(frame, input_size)
            t0 = time.time()
            pred = session.run(None, {input_name: blob})[0].squeeze(0)
            fps_latency = time.time() - t0
            dets = postprocess(pred, ratio, pad, conf_thres, iou_thres)
            draw_boxes(frame, dets)
            cv2.putText(frame, f"persons: {len(dets)}  {1/fps_latency:.1f} FPS",
                        (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.imshow("YOLOv5 Person Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    # ── Folder ──
    if os.path.isdir(source):
        files = sorted(
            [str(p) for p in Path(source).iterdir()
             if p.suffix.lstrip(".").lower() in (IMG_FORMATS | VID_FORMATS)]
        )
    else:
        files = [source]

    for file_path in files:
        if is_image(file_path):
            img = cv2.imread(file_path)
            assert img is not None, f"Cannot read image: {file_path}"
            blob, ratio, pad = preprocess(img, input_size)
            pred = session.run(None, {input_name: blob})[0].squeeze(0)
            dets = postprocess(pred, ratio, pad, conf_thres, iou_thres)
            draw_boxes(img, dets)
            print(f"[{Path(file_path).name}] {len(dets)} person(s) detected")
            if view:
                cv2.imshow("YOLOv5 Person Detection", img)
                cv2.waitKey(0)
            if not nosave:
                out_path = save_dir / Path(file_path).name
                cv2.imwrite(str(out_path), img)
                print(f"  Saved → {out_path}")

        elif is_video(file_path):
            cap = cv2.VideoCapture(file_path)
            assert cap.isOpened(), f"Cannot open video: {file_path}"
            fps   = cap.get(cv2.CAP_PROP_FPS) or 30
            W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            out_path = save_dir / Path(file_path).name if not nosave else None
            writer = None
            if out_path:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

            print(f"[{Path(file_path).name}] {total} frames, {fps:.1f} fps")
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                blob, ratio, pad = preprocess(frame, input_size)
                pred = session.run(None, {input_name: blob})[0].squeeze(0)
                dets = postprocess(pred, ratio, pad, conf_thres, iou_thres)
                draw_boxes(frame, dets)
                if view:
                    cv2.putText(frame, f"persons: {len(dets)}",
                                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                    cv2.imshow("YOLOv5 Person Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if writer:
                    writer.write(frame)

            cap.release()
            if writer:
                writer.release()
                print(f"  Saved → {out_path}")
            cv2.destroyAllWindows()

    print("[Done]")


# ────────────────────────────── CLI ──────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="YOLOv5 ONNX Person Detection")
    p.add_argument("--weights",    default="yolov5m.onnx",   help="ONNX model path")
    p.add_argument("--source",     default="0",              help="image / video / folder / webcam index")
    p.add_argument("--input-size", type=int, default=640,    help="inference size (px)")
    p.add_argument("--conf",       type=float, default=0.40, help="confidence threshold")
    p.add_argument("--iou",        type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--save-dir",   default="runs/detect",    help="output folder")
    p.add_argument("--nosave",     action="store_true",      help="do not save results")
    p.add_argument("--view",       action="store_true",      help="display results in window")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        weights=args.weights,
        source=args.source,
        input_size=args.input_size,
        conf_thres=args.conf,
        iou_thres=args.iou,
        save_dir=args.save_dir,
        nosave=args.nosave,
        view=args.view,
    )
