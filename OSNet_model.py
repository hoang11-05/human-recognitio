"""
ONNX inference script for osnet_ain_x1_0 person re-identification model.

Supports both CPU and CUDA execution providers.

Features:
  - Extract 512-dim feature vectors from person crop images
  - Compare two persons (same/different person)
  - Batch feature extraction from a folder of images
  - Gallery search: find a query person in a gallery of images

Install:
  pip install onnxruntime          # CPU only
  pip install onnxruntime-gpu      # CPU + CUDA (do NOT install both)
  pip install opencv-python numpy

Usage:
  # Extract features from images
  python tools/inference_onnx.py --onnx osnet_ain_x1_0.onnx --images person1.jpg person2.jpg

  # Compare two persons
  python tools/inference_onnx.py --onnx osnet_ain_x1_0.onnx --compare person1.jpg person2.jpg

  # Extract features from all images in a folder
  python tools/inference_onnx.py --onnx osnet_ain_x1_0.onnx --gallery-dir gallery/

  # Search for a query person in a gallery
  python tools/inference_onnx.py --onnx osnet_ain_x1_0.onnx --query query.jpg --gallery-dir gallery/ --top-k 5

  # Force CPU mode
  python tools/inference_onnx.py --onnx osnet_ain_x1_0.onnx --device cpu --images person1.jpg
"""

import argparse
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError(
        "onnxruntime is required. Install with:\n"
        "  pip install onnxruntime          # CPU only\n"
        "  pip install onnxruntime-gpu      # CPU + CUDA"
    )

# ─────────────────── Constants ───────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─────────────────── ONNX ReID Model ───────────────────
class ONNXReIDModel:
    """
    ONNX-based person re-identification feature extractor.

    Input:  Person crop image (BGR numpy array from cv2, or file path)
    Output: 512-dim L2-normalized feature vector (numpy array)

    Spec:
        ┌─────────────────────────────────────────────────────────┐
        │  Input                                                  │
        │    Name:   'input'                                      │
        │    Shape:  (batch_size, 3, 256, 128)   [N, C, H, W]    │
        │    Type:   float32                                      │
        │    Format: RGB, normalized with ImageNet mean/std       │
        │                                                         │
        │  Output                                                 │
        │    Name:   'output'                                     │
        │    Shape:  (batch_size, 512)           [N, D]           │
        │    Type:   float32                                      │
        │    Desc:   512-dim appearance feature embedding         │
        └─────────────────────────────────────────────────────────┘

    Preprocessing pipeline:
        1. Resize to 256×128 (height×width)
        2. BGR → RGB
        3. Scale pixel values to [0, 1]
        4. Normalize with ImageNet mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]
        5. Transpose HWC → CHW
        6. Add batch dimension

    Post-processing:
        L2-normalize the output feature vector
    """

    def __init__(self, onnx_path: str, device: str = "cuda"):
        """
        Args:
            onnx_path: Path to .onnx model file.
            device: 'cpu' or 'cuda'. If 'cuda' is requested but unavailable,
                    falls back to CPU automatically.
        """
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        # Configure execution providers
        if device == "cuda":
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                    },
                ),
                "CPUExecutionProvider",  # fallback
            ]
        else:
            providers = ["CPUExecutionProvider"]

        # Session options — memory-optimized for re-ID (small crops, sequential inference)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        self.session = ort.InferenceSession(
            onnx_path, sess_options=sess_options, providers=providers
        )

        # Report active provider
        active = self.session.get_providers()
        self.device_name = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
        print(f"ONNX Runtime providers: {active}")
        print(f"Running on: {self.device_name}")

        # Read model metadata
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        # input_shape is like ['batch_size', 3, 256, 128] or [1, 3, 256, 128]
        self.input_height = input_shape[2] if isinstance(input_shape[2], int) else 256
        self.input_width = input_shape[3] if isinstance(input_shape[3], int) else 128
        self.feature_dim = self.session.get_outputs()[0].shape[-1]
        if not isinstance(self.feature_dim, int):
            self.feature_dim = 512  # default for osnet_ain_x1_0

        print(
            f"Model: input=({self.input_height}x{self.input_width}), "
            f"output={self.feature_dim}-dim feature"
        )

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess a single image (BGR uint8 numpy array) to model input tensor.

        Uses PIL for resize to exactly match the author's torchvision.transforms.Resize
        which uses PIL BILINEAR interpolation internally.

        Args:
            image: BGR image from cv2.imread(), shape (H, W, 3), dtype uint8

        Returns:
            Preprocessed tensor, shape (1, 3, 256, 128), dtype float32
        """
        # BGR → RGB and convert to PIL Image (same as author's pipeline)
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        # Resize using PIL BILINEAR (matches torchvision.transforms.Resize default)
        pil_img = pil_img.resize(
            (self.input_width, self.input_height), Image.BILINEAR
        )
        # PIL Image → numpy, uint8 [0,255] → float32 [0,1] (same as torchvision.ToTensor)
        img = np.array(pil_img, dtype=np.float32) / 255.0
        # ImageNet normalization (same as torchvision.Normalize)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        # HWC → CHW
        img = np.transpose(img, (2, 0, 1))
        # Add batch dimension
        img = np.expand_dims(img, axis=0).astype(np.float32)
        return img

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """L2-normalize feature vectors."""
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)  # avoid division by zero
        return features / norms

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract feature vector from a single BGR image.

        Args:
            image: BGR image, shape (H, W, 3), dtype uint8

        Returns:
            L2-normalized feature vector, shape (512,)
        """
        tensor = self.preprocess(image)
        output = self.session.run([self.output_name], {self.input_name: tensor})
        features = self._normalize_features(output[0])
        return features[0]  # shape (512,)

    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract features for a batch of BGR images.

        Args:
            images: List of BGR images, each (H, W, 3)

        Returns:
            L2-normalized features, shape (N, 512)
        """
        batch = np.concatenate([self.preprocess(img) for img in images], axis=0)
        output = self.session.run([self.output_name], {self.input_name: batch})
        return self._normalize_features(output[0])

    def extract_from_paths(
        self, image_paths: List[str], batch_size: int = 32
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from a list of image file paths with batching.

        Returns:
            features: shape (N, 512)
            valid_paths: list of paths that were successfully loaded
        """
        all_features = []
        valid_paths = []
        batch_images = []
        batch_paths = []

        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                print(f"WARNING: Cannot read {path}, skipping.")
                continue
            batch_images.append(img)
            batch_paths.append(path)

            if len(batch_images) >= batch_size:
                feats = self.extract_batch(batch_images)
                all_features.append(feats)
                valid_paths.extend(batch_paths)
                batch_images = []
                batch_paths = []

        # Last batch
        if batch_images:
            feats = self.extract_batch(batch_images)
            all_features.append(feats)
            valid_paths.extend(batch_paths)

        if not all_features:
            return np.empty((0, self.feature_dim)), []

        return np.concatenate(all_features, axis=0), valid_paths


# ─────────────────── Distance metrics ───────────────────
def cosine_distance(feat1: np.ndarray, feat2: np.ndarray) -> float:
    """Cosine distance between two L2-normalized feature vectors. Range [0, 2]."""
    return float(1.0 - np.dot(feat1, feat2))


def euclidean_distance(feat1: np.ndarray, feat2: np.ndarray) -> float:
    """Euclidean distance between two feature vectors."""
    return float(np.linalg.norm(feat1 - feat2))


# ─────────────────── Helper functions ───────────────────
def collect_images(directory: str) -> List[str]:
    """Collect all image files from a directory."""
    paths = []
    for root, _, files in os.walk(directory):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(os.path.join(root, f))
    paths.sort()
    return paths


def print_comparison(path1: str, path2: str, cos_dist: float, euc_dist: float):
    """Print comparison result between two persons."""
    # Threshold: cosine distance < 0.3 generally indicates same person
    # for osnet_ain_x1_0 trained on MSMT17.
    # Tune this threshold based on your specific dataset and use case.
    threshold = 0.3
    same = cos_dist < threshold
    verdict = "SAME PERSON" if same else "DIFFERENT PERSON"
    print(f"\n{'='*60}")
    print(f"  Image A: {path1}")
    print(f"  Image B: {path2}")
    print(f"  Cosine distance:    {cos_dist:.4f}")
    print(f"  Euclidean distance: {euc_dist:.4f}")
    print(f"  Verdict: {verdict}  (threshold={threshold})")
    print(f"{'='*60}")


# ─────────────────── CLI Entry Points ───────────────────
def cmd_extract(args):
    """Extract and print feature vectors from images."""
    model = ONNXReIDModel(args.onnx, device=args.device)
    for path in args.images:
        img = cv2.imread(path)
        if img is None:
            print(f"ERROR: Cannot read {path}")
            continue
        t0 = time.perf_counter()
        feat = model.extract(img)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"\n[{path}]  ({elapsed:.1f} ms)")
        print(f"  Shape: {feat.shape}")
        print(f"  Norm:  {np.linalg.norm(feat):.6f}")
        print(f"  First 10 values: {feat[:10]}")


def cmd_compare(args):
    """Compare two person images."""
    if len(args.compare) != 2:
        print("ERROR: --compare requires exactly 2 image paths.")
        return

    model = ONNXReIDModel(args.onnx, device=args.device)
    img1 = cv2.imread(args.compare[0])
    img2 = cv2.imread(args.compare[1])

    if img1 is None:
        print(f"ERROR: Cannot read {args.compare[0]}")
        return
    if img2 is None:
        print(f"ERROR: Cannot read {args.compare[1]}")
        return

    feat1 = model.extract(img1)
    feat2 = model.extract(img2)

    cos_dist = cosine_distance(feat1, feat2)
    euc_dist = euclidean_distance(feat1, feat2)
    print_comparison(args.compare[0], args.compare[1], cos_dist, euc_dist)


def cmd_gallery(args):
    """Extract features from all images in a directory."""
    model = ONNXReIDModel(args.onnx, device=args.device)
    image_paths = collect_images(args.gallery_dir)

    if not image_paths:
        print(f"No images found in {args.gallery_dir}")
        return

    print(f"\nExtracting features from {len(image_paths)} images...")
    t0 = time.perf_counter()
    features, valid_paths = model.extract_from_paths(image_paths, batch_size=args.batch_size)
    elapsed = time.perf_counter() - t0

    print(f"Done! {len(valid_paths)} images in {elapsed:.2f}s ({len(valid_paths)/elapsed:.1f} img/s)")
    print(f"Feature matrix shape: {features.shape}")

    # Optionally save features
    if args.save_features:
        np.savez(
            args.save_features,
            features=features,
            paths=np.array(valid_paths),
        )
        print(f"Features saved to {args.save_features}")


def cmd_search(args):
    """Search for a query person in a gallery."""
    model = ONNXReIDModel(args.onnx, device=args.device)

    # Load query
    query_img = cv2.imread(args.query)
    if query_img is None:
        print(f"ERROR: Cannot read query image {args.query}")
        return
    query_feat = model.extract(query_img)

    # Load gallery
    gallery_paths = collect_images(args.gallery_dir)
    if not gallery_paths:
        print(f"No images found in {args.gallery_dir}")
        return

    print(f"Query: {args.query}")
    print(f"Gallery: {len(gallery_paths)} images in {args.gallery_dir}")
    print("Extracting gallery features...")

    gallery_feats, valid_paths = model.extract_from_paths(gallery_paths, batch_size=args.batch_size)

    # Compute cosine distances
    # query_feat (512,) @ gallery_feats.T (512, N) → similarities (N,)
    similarities = gallery_feats @ query_feat  # cosine similarity (features are L2-normalized)
    distances = 1.0 - similarities  # cosine distance

    # Sort by distance (ascending = most similar first)
    indices = np.argsort(distances)
    top_k = min(args.top_k, len(indices))

    print(f"\nTop-{top_k} matches:")
    print(f"{'Rank':<6}{'Distance':<12}{'Path'}")
    print("-" * 60)
    for rank, idx in enumerate(indices[:top_k], 1):
        print(f"{rank:<6}{distances[idx]:<12.4f}{valid_paths[idx]}")


def main():
    parser = argparse.ArgumentParser(
        description="ONNX Person ReID Inference (osnet_ain_x1_0)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract features
  python tools/inference_onnx.py --onnx model.onnx --images img1.jpg img2.jpg

  # Compare two persons
  python tools/inference_onnx.py --onnx model.onnx --compare person_a.jpg person_b.jpg

  # Extract gallery features and save
  python tools/inference_onnx.py --onnx model.onnx --gallery-dir gallery/ --save-features gallery.npz

  # Search query in gallery
  python tools/inference_onnx.py --onnx model.onnx --query query.jpg --gallery-dir gallery/ --top-k 10
""",
    )
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model file")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="Execution device (default: cuda, auto-fallback to cpu)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for batch extraction")

    # Mode: extract features
    parser.add_argument("--images", nargs="+", help="Image paths to extract features from")

    # Mode: compare two persons
    parser.add_argument("--compare", nargs=2, metavar="IMG", help="Compare two person images")

    # Mode: gallery extraction
    parser.add_argument("--gallery-dir", type=str, help="Directory of gallery images")
    parser.add_argument("--save-features", type=str, help="Save extracted features to .npz file")

    # Mode: query search
    parser.add_argument("--query", type=str, help="Query image path (use with --gallery-dir)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top matches to show")

    args = parser.parse_args()

    # Determine which mode to run
    if args.compare:
        cmd_compare(args)
    elif args.query and args.gallery_dir:
        cmd_search(args)
    elif args.gallery_dir:
        cmd_gallery(args)
    elif args.images:
        cmd_extract(args)
    else:
        parser.print_help()
        print("\nERROR: Specify one of: --images, --compare, --gallery-dir, or --query + --gallery-dir")


if __name__ == "__main__":
    main()
