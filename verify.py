#!/usr/bin/env python3
"""
CLI tool for offline handwritten signature verification using the exported
TFLite Siamese DenseNet121 backbone (models/signature_backbone.tflite).

Examples:
    # Verify one or more query signatures against 3 genuine reference signatures
    python verify.py --refs samples/ID1-G1.png samples/ID1-G2.png samples/ID1-G3.png --query samples/ID1-G4.png samples/ID1-F1.png

    # Run a 3-signature enrollment consistency check
    python verify.py --refs samples/ID1-G1.png samples/ID1-G2.png samples/ID1-F1.png --check-refs
"""

import argparse
import os
import sys

import cv2
import numpy as np

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "signature_backbone.tflite"
)
TARGET_SIZE = (128, 384)  # (height, width)
THRESHOLD_3SIG = 0.4347
THRESHOLD_1V1 = 0.4982
SCORE_STEEPNESS = 8.0
MIN_GENUINE_PCT = 70.0


def load_tflite_interpreter(model_path: str):
    """Load TFLite Interpreter via LiteRT, tflite_runtime, or TensorFlow."""
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    except ImportError:
        pass
    import tensorflow as tf
    return tf.lite.Interpreter(model_path=model_path)


def preprocess_signature_image(path: str, target_size=TARGET_SIZE) -> np.ndarray:
    """
    Exact preprocessing pipeline from notebooks/Model.ipynb and app/MobileApp.py:
    RGBA white composite -> illumination normalization -> Otsu ink-mask segmentation
    (preserving stroke gray levels) -> connected-components tight crop ->
    aspect-preserving resize & white padding -> RGB float32 in [-1.0, 1.0].
    """
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not read image: {path}")

    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        image = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    elif raw.ndim == 3:
        image = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        image = raw

    max_dim = max(image.shape[:2])
    if max_dim > 1000:
        scale_down = 1000.0 / max_dim
        image = cv2.resize(
            image,
            (
                max(1, int(round(image.shape[1] * scale_down))),
                max(1, int(round(image.shape[0] * scale_down))),
            ),
            interpolation=cv2.INTER_AREA,
        )

    bg = cv2.GaussianBlur(image, (51, 51), 0)
    norm = cv2.divide(image, np.maximum(bg, 1), scale=255)
    _, bg_mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    image = np.where(bg_mask == 255, 255, norm).astype(np.uint8)

    ink_mask = (bg_mask == 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    valid = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 15]
    if valid:
        x1 = min(stats[i, cv2.CC_STAT_LEFT] for i in valid)
        y1 = min(stats[i, cv2.CC_STAT_TOP] for i in valid)
        x2 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in valid)
        y2 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in valid)
        pad = 10
        image = image[
            max(0, y1 - pad):min(image.shape[0], y2 + pad),
            max(0, x1 - pad):min(image.shape[1], x2 + pad),
        ]

    margin = 16
    th, tw = target_size
    h, w = image.shape
    scale = min((th - 2 * margin) / max(h, 1), (tw - 2 * margin) / max(w, 1))
    nh = min(th, max(1, int(round(h * scale))))
    nw = min(tw, max(1, int(round(w * scale))))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)

    top = (th - nh) // 2
    bottom = th - nh - top
    left = (tw - nw) // 2
    right = tw - nw - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=255
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB).astype(np.float32)
    return (rgb / 127.5) - 1.0


def dist_to_match_pct(dist: float, threshold: float, k: float = SCORE_STEEPNESS) -> float:
    return float(100.0 / (1.0 + np.exp(k * (dist - threshold))))


class SignatureVerifierCLI:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"TFLite model not found: {model_path}")
        self.interpreter = load_tflite_interpreter(model_path)
        self.interpreter.allocate_tensors()
        self.input_idx = self.interpreter.get_input_details()[0]["index"]
        self.output_idx = self.interpreter.get_output_details()[0]["index"]

    def embed(self, image_path: str) -> np.ndarray:
        tensor = preprocess_signature_image(image_path)
        batch = np.expand_dims(tensor, axis=0).astype(np.float32)
        self.interpreter.set_tensor(self.input_idx, batch)
        self.interpreter.invoke()
        emb = self.interpreter.get_tensor(self.output_idx)[0].copy()
        return emb / max(float(np.linalg.norm(emb)), 1e-9)

    def check_three_references(self, ref_paths, threshold: float = THRESHOLD_1V1):
        if len(ref_paths) != 3:
            raise ValueError("--check-refs requires exactly 3 reference images.")
        embs = np.stack([self.embed(p) for p in ref_paths], axis=0)
        dist_mat = np.linalg.norm(embs[:, None, :] - embs[None, :, :], axis=-1)

        pct_mat = np.zeros((3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                if i != j:
                    pct_mat[i, j] = dist_to_match_pct(float(dist_mat[i, j]), threshold)

        credibility = np.array(
            [max(pct_mat[j, k] for k in range(3) if k != j) / 100.0 for j in range(3)]
        ) ** 2

        results = []
        for i in range(3):
            others = [j for j in range(3) if j != i]
            w = credibility[others]
            scores = pct_mat[i, others]
            score_i = float(np.sum(w * scores) / np.sum(w)) if w.sum() > 1e-12 else float(np.mean(scores))
            results.append((ref_paths[i], score_i, score_i >= MIN_GENUINE_PCT))
        return results

    def verify_queries(self, ref_paths, query_paths, threshold: float = THRESHOLD_3SIG):
        ref_embs = np.stack([self.embed(p) for p in ref_paths], axis=0)
        proto = ref_embs.mean(axis=0)
        proto = proto / max(float(np.linalg.norm(proto)), 1e-9)

        results = []
        for q_path in query_paths:
            q_emb = self.embed(q_path)
            dist = float(np.linalg.norm(q_emb - proto))
            pct = dist_to_match_pct(dist, threshold)
            verdict = "GENUINE" if pct >= MIN_GENUINE_PCT else "FORGED"
            results.append((q_path, dist, pct, verdict))
        return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify handwritten signatures using the TFLite Siamese DenseNet121 model."
    )
    parser.add_argument(
        "--refs",
        nargs="+",
        required=True,
        help="Path(s) to genuine reference signature images (3 recommended).",
    )
    parser.add_argument(
        "--query",
        nargs="+",
        help="Path(s) to query signature image(s) to verify against the reference bank.",
    )
    parser.add_argument(
        "--check-refs",
        action="store_true",
        help="Run a 3-signature enrollment consistency check on --refs.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help=f"Path to TFLite model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override distance threshold (default: 0.4347 for bank verification, 0.4982 for 1v1).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.query and not args.check_refs:
        print("Error: Provide --query <images...> and/or --check-refs.", file=sys.stderr)
        sys.exit(2)

    verifier = SignatureVerifierCLI(args.model)

    if args.check_refs:
        thr_1v1 = args.threshold if args.threshold is not None else THRESHOLD_1V1
        print(f"\n=== 3-Signature Consistency Check (1v1 threshold={thr_1v1:.4f}) ===")
        for path, pct, keep in verifier.check_three_references(args.refs, threshold=thr_1v1):
            status = "KEEP" if keep else "REPLACE"
            print(f"  [{status:7s}] {pct:5.1f}%  {path}")

    if args.query:
        default_thr = THRESHOLD_1V1 if len(args.refs) == 1 else THRESHOLD_3SIG
        thr = args.threshold if args.threshold is not None else default_thr
        print(f"\n=== Signature Verification ({len(args.refs)} reference(s), threshold={thr:.4f}) ===")
        for path, dist, pct, verdict in verifier.verify_queries(args.refs, args.query, threshold=thr):
            print(f"  [{verdict:7s}] Match: {pct:5.1f}% | Dist: {dist:.4f} | {path}")


if __name__ == "__main__":
    main()
