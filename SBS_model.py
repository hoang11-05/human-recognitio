# encoding: utf-8
"""
Person Re-ID: Compare two images using ONNX model.

Usage:
    python compare_reid.py --model msmt_sbs_R50-ibn.onnx --compare person2.jpg person3.jpg
    python compare_reid.py --model msmt_sbs_R50-ibn.onnx --compare person2.jpg person3.jpg --threshold 0.45
    python compare_reid.py --model msmt_sbs_R50-ibn.onnx --compare person2.jpg person3.jpg --device cuda
"""

import argparse
import sys

import cv2
import numpy as np
import onnxruntime as ort

# ---------------------------------------------------------------------------
# Defaults for SBS R50-IBN (MSMT17): INPUT.SIZE_TEST = [384, 128]
# Normalization is baked into the ONNX model — no manual norm needed.
# ---------------------------------------------------------------------------
DEFAULT_HEIGHT = 384
DEFAULT_WIDTH  = 128


# ========================== Preprocessing ==================================

def preprocess(image_path: str, height: int, width: int) -> np.ndarray:
    """
    Load and preprocess one image.
    Returns np.ndarray shape (1, 3, H, W), dtype float32.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = img[:, :, ::-1]                                        # BGR -> RGB
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)
    img = img.astype(np.float32).transpose(2, 0, 1)              # HWC -> CHW
    return img[np.newaxis, ...]                                   # (1, C, H, W)


# ========================== Feature Extraction =============================

def l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, ord=2)
    return v / (norm + np.finfo(np.float32).eps)


def extract_feature(session, input_name: str, image_path: str,
                    height: int, width: int) -> np.ndarray:
    """Run inference and return L2-normalized feature vector (D,)."""
    batch = preprocess(image_path, height, width)
    feat = session.run(None, {input_name: batch})[0][0]  # (D,)
    return l2_normalize(feat)


# ========================== Distance Metrics ===============================

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance = 1 - cosine_similarity. Range [0, 2]."""
    return float(1.0 - np.dot(a, b))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ========================== Module-friendly Class ===========================

class SBSReIDModel:
    """
    Wrapper class for SBS R50-IBN ONNX person re-identification.
    Accepts BGR numpy arrays (same API style as ONNXReIDModel in OSNet_model.py).
    """

    def __init__(self, onnx_path: str = "msmt_sbs_R50-ibn.onnx", device: str = "cpu"):
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )

        # Session options — memory-optimized for re-ID (small crops, sequential inference)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        self.session = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=providers)

        active = self.session.get_providers()
        self.device_name = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
        print(f"[SBS] ONNX providers: {active}  |  Running on: {self.device_name}")

        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name

        inp_shape = inp.shape
        self.input_height = inp_shape[2] if isinstance(inp_shape[2], int) else DEFAULT_HEIGHT
        self.input_width  = inp_shape[3] if isinstance(inp_shape[3], int) else DEFAULT_WIDTH
        self.feature_dim  = out.shape[1] if isinstance(out.shape[1], int) else 2048

        print(f"[SBS] Model: input=({self.input_height}x{self.input_width}), "
              f"output={self.feature_dim}-dim feature")

    def preprocess_bgr(self, image: np.ndarray) -> np.ndarray:
        """Preprocess BGR numpy array → (1, 3, H, W) float32 tensor."""
        img = image[:, :, ::-1]  # BGR → RGB
        img = cv2.resize(img, (self.input_width, self.input_height),
                         interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32).transpose(2, 0, 1)  # HWC → CHW
        return img[np.newaxis, ...]  # (1, C, H, W)

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract L2-normalized feature vector from a single BGR image.
        Args:
            image: BGR image, shape (H, W, 3), dtype uint8
        Returns:
            L2-normalized feature vector, shape (D,)
        """
        batch = self.preprocess_bgr(image)
        feat = self.session.run(None, {self.input_name: batch})[0][0]
        return l2_normalize(feat)

    def extract_batch(self, images) -> np.ndarray:
        """Extract features for a list of BGR images. Returns (N, D)."""
        batch = np.concatenate([self.preprocess_bgr(img) for img in images], axis=0)
        feats = self.session.run(None, {self.input_name: batch})[0]
        return np.array([l2_normalize(f) for f in feats])


# ========================== Main Logic =====================================

def main():
    parser = argparse.ArgumentParser(
        description="Person Re-ID: compare two images with an ONNX model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python compare_reid.py --model msmt_sbs_R50-ibn.onnx "
               "--compare person2.jpg person3.jpg",
    )
    parser.add_argument(
        "--model", required=True,
        help="Path to the ONNX model file.",
    )
    parser.add_argument(
        "--compare", nargs=2, metavar=("IMAGE_A", "IMAGE_B"), required=True,
        help="Two image paths to compare.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Cosine distance threshold: < threshold → SAME PERSON (default: 0.5).",
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu",
        help="Inference device (default: cpu).",
    )
    parser.add_argument(
        "--height", type=int, default=DEFAULT_HEIGHT,
        help=f"Input image height (default: {DEFAULT_HEIGHT}).",
    )
    parser.add_argument(
        "--width", type=int, default=DEFAULT_WIDTH,
        help=f"Input image width (default: {DEFAULT_WIDTH}).",
    )
    args = parser.parse_args()

    # ---- Load ONNX session ----
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if args.device == "cuda"
        else ["CPUExecutionProvider"]
    )
    try:
        session = ort.InferenceSession(args.model, providers=providers)
    except Exception as e:
        print(f"ERROR: Failed to load model '{args.model}': {e}", file=sys.stderr)
        sys.exit(1)

    active_providers = session.get_providers()
    device_label = "GPU (CUDA)" if "CUDAExecutionProvider" in active_providers else "CPU"

    inp  = session.get_inputs()[0]
    out  = session.get_outputs()[0]
    input_name = inp.name

    # Infer spatial size from model metadata (if static), else use defaults
    inp_shape = inp.shape   # e.g. ['batch', 3, 384, 128] or [1, 3, 384, 128]
    h = args.height
    w = args.width
    try:
        if isinstance(inp_shape[2], int):
            h = inp_shape[2]
        if isinstance(inp_shape[3], int):
            w = inp_shape[3]
    except (IndexError, TypeError):
        pass

    feat_dim = out.shape[1] if isinstance(out.shape[1], int) else "?"

    print(f"ONNX Runtime providers: {active_providers}")
    print(f"Running on: {device_label}")
    print(f"Model: input=({h}x{w}), output={feat_dim}-dim feature")
    print()

    # ---- Extract features ----
    img_a, img_b = args.compare

    try:
        feat_a = extract_feature(session, input_name, img_a, h, w)
        feat_b = extract_feature(session, input_name, img_b, h, w)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # ---- Compute distances ----
    cos_dist = cosine_distance(feat_a, feat_b)
    euc_dist = euclidean_distance(feat_a, feat_b)
    cos_sim  = 1.0 - cos_dist

    verdict  = "SAME PERSON" if cos_dist < args.threshold else "DIFFERENT PERSON"

    # ---- Print results ----
    sep = "=" * 60
    print(sep)
    print(f"  Image A : {img_a}")
    print(f"  Image B : {img_b}")
    print(f"  Cosine similarity:  {cos_sim:.4f}")
    print(f"  Cosine distance:    {cos_dist:.4f}")
    print(f"  Euclidean distance: {euc_dist:.4f}")
    print(f"  Verdict: {verdict}  (threshold={args.threshold})")
    print(sep)


if __name__ == "__main__":
    main()
