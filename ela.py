"""
Temporal Error Level Analysis (ELA) for video frame tamper detection.

This module implements temporal ELA analysis for YouTube video authenticity
verification. ELA detects compression inconsistencies that arise when frames
have been manipulated, recompressed, or spliced into a video stream.

Forensic Rationale:
- JPEG compression creates characteristic artifacts that vary spatially
- When a frame is recompressed at different quality levels, these artifacts
  appear inconsistent, revealing tampering boundaries
- Temporal analysis across multiple frames helps distinguish natural changes
  (scene cuts) from artificial ones (splicing, editing)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

from log_utils import get_logger, setup_logging

logger = get_logger(__name__)

try:
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import ruptures as rt
    from scenedetect import open_video, ContentDetector, SceneManager
except ImportError as e:
    missing_pkg = (
        str(e).split("'")[-2]
        if "'" in str(e)
        else str(e).split("'')")[-1]
        if "''" in str(e)
        else "unknown"
    )
    sys.exit(
        f"Missing required dependency: {missing_pkg}. "
        f"Install with: uv add numpy Pillow ruptures scenedetect matplotlib opencv-python"
    )


def compute_ela(frame_path: str, quality: int = 90) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Error Level Analysis (ELA) for a single frame.

    ELA reveals compression inconsistencies by recompressing the image at a
    specified JPEG quality and comparing the result to the original. Regions
    that were previously compressed at a lower quality will show artifacts
    due to double compression.

    Forensic Rationale:
    - Different compression artifacts between original and recompressed frames
      indicate potential prior manipulation
    - The difference map highlights areas of inconsistent compression quality
    - RGB channels are analyzed separately to capture chromatic inconsistencies

    Args:
        frame_path: Path to the input image frame
        quality: JPEG quality level for recompression (default 90)

    Returns:
        Tuple of (raw_int16_diff, uint8_diff_for_visualization):
        - raw_int16_diff: Signed 16-bit difference for accurate analysis
        - uint8_diff_for_visualization: 8-bit difference suitable for visualization
    """
    img = Image.open(frame_path).convert("RGB")

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    resaved_img = Image.open(buffer).convert("RGB")
    original_arr = np.array(img, dtype=np.int16)
    resaved_arr = np.array(resaved_img, dtype=np.int16)

    diff = np.abs(original_arr - resaved_arr)

    uint8_diff = np.clip(diff, 0, 255).astype(np.uint8)

    return diff, uint8_diff


def ela_features(diff: np.ndarray, block_size: int = 16) -> np.ndarray:
    """
    Compute ELA feature vector from a difference map.

    Features capture different aspects of the error distribution that are
    indicative of compression anomalies:

    Forensic Rationale:
    - mean_err: Overall compression error level (lower = better quality)
    - std_err: Variability in errors (higher = inconsistent compression)
    - hf_energy: High-frequency content from Laplacian
      - Elevated values suggest compression artifacts or edge discontinuities
    - block_var: Variance of block-wise mean errors
      - Primary temporal signal for changepoint detection
      - Sudden changes indicate splice boundaries where blocks have different
        compression histories or natural scene cuts

    Args:
        diff: 3-channel error difference array (RGB)
        block_size: Size of blocks for block variance computation (default 16)

    Returns:
        4-element array: [mean_err, std_err, hf_energy, block_var]
    """
    gray = np.mean(diff, axis=2)

    mean_err = float(np.mean(gray))
    std_err = float(np.std(gray))

    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
    laplacian = cv2.filter2D(gray.astype(np.float64), -1, kernel)
    hf_energy = float(np.mean(np.abs(laplacian)))

    h = gray.shape[0] // block_size
    w = gray.shape[1] // block_size

    if h == 0 or w == 0:
        block_var = 0.0
    else:
        block_means = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                block_means[i, j] = np.mean(
                    gray[
                        i * block_size : (i + 1) * block_size,
                        j * block_size : (j + 1) * block_size,
                    ]
                )
        block_var = float(np.var(block_means))

    return np.array([mean_err, std_err, hf_energy, block_var], dtype=np.float64)


def build_feature_matrix(
    frame_paths: list[str], quality: int = 90, progress_every: int = 50
) -> np.ndarray:
    """
    Build feature matrix across all frames.

    Forensic Rationale:
    - Temporal consistency in ELA features indicates authentic compression
    - Sudden changes in any feature suggest manipulation or scene cut
    - Processing frames in order preserves temporal relationships

    Args:
        frame_paths: List of frame file paths in temporal order
        quality: JPEG quality for recompression
        progress_every: Print progress every N frames (default 50)

    Returns:
        Feature matrix of shape (n_frames, 4)
    """
    n_frames = len(frame_paths)
    features = np.zeros((n_frames, 4), dtype=np.float64)

    for idx, path in enumerate(frame_paths):
        if (idx + 1) % progress_every == 0:
            logger.info(f"Processing frame {idx + 1}/{n_frames}: {Path(path).name}")

        diff, _ = compute_ela(path, quality)
        features[idx] = ela_features(diff)

    return features


def normalize_features(X: np.ndarray) -> np.ndarray:
    """
    Z-score normalize features for changepoint detection.

    Forensic Rationale:
    - Normalization ensures all features contribute equally to detection
    - Z-scores enable comparison across videos with different quality levels
    - Epsilon guard prevents division by zero for constant features

    Args:
        X: Feature matrix of shape (n_frames, n_features)

    Returns:
        Normalized feature matrix with mean 0 and std 1 per column
    """
    epsilon = 1e-10
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < epsilon, epsilon, std)

    return (X - mean) / std


def detect_changepoints(
    signal: np.ndarray,
    penalty: float = 3.0,
    multivariate: bool = False,
    n_bkps: int = 1,
) -> list[int]:
    """
    Detect changepoints in ELA feature signals.

    Forensic Rationale:
    - Changepoints indicate boundaries where compression characteristics change
    - PELT algorithm is computationally efficient for 1D and multivariate signals
    - RBF model balances cost functions to detect abrupt changes
    - Multiple changepoints are detected when justified by penalty

    Args:
        signal: 1D array (block_var column) or 2D array (n_frames, n_features)
        penalty: Penalty for adding changepoints (higher = fewer changepoints)
        multivariate: If True, treat as 2D matrix; if False, treat as 1D
        n_bkps: Expected number of changepoints (default 1 for single segmentation)

    Returns:
        List of changepoint frame indices
    """
    if not multivariate:
        if signal.ndim == 1:
            s = signal
        else:
            s = signal[:, 3] if signal.shape[1] > 3 else signal[:, 0]
    else:
        s = signal

    algo = rt.Pelt(model="rbf", min_size=3, jump=5)
    algo.fit(s)
    change_points = algo.predict(pen=penalty)

    result = [cp - 1 for cp in change_points[:-1]]
    result = [cp for cp in result if 0 <= cp < len(signal)]

    return result


def effect_size(signal: np.ndarray, cp_idx: int, window: int = 10) -> float:
    """
    Compute Cohen's d effect size around a changepoint.

    Forensic Rationale:
    - Effect size quantifies the magnitude of compression artifact change
    - Large effect sizes (>0.8) indicate significant tampering or scene cut
    - Window size determines sensitivity to boundary transitions

    Args:
        signal: 1D signal of block_var values
        cp_idx: Changepoint index
        window: Number of frames before/after for comparison (default 10)

    Returns:
        Cohen's d effect size
    """
    Epsilon = 1e-10

    before_start = max(0, cp_idx - window)
    before_end = max(0, cp_idx)
    after_start = min(len(signal), cp_idx)
    after_end = min(len(signal), cp_idx + window)

    before = signal[before_start:before_end]
    after = signal[after_start:after_end]

    if len(before) == 0 or len(after) == 0:
        return 0.0

    mean1, mean2 = np.mean(before), np.mean(after)
    n1, n2 = len(before), len(after)
    var1, var2 = np.var(before, ddof=1), np.var(after, ddof=1)

    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    pooled_std = max(pooled_std, Epsilon)

    return float((mean1 - mean2) / pooled_std)


def detect_scene_cuts(
    video_path: str,
    threshold: float = 27,
    min_scene_len: int = 15,
) -> list[int]:
    """
    Detect scene cuts in video using PySceneDetect.

    Forensic Rationale:
    - Scene cuts create natural ELA discontinuities
    - Identifying them helps filter false positives in tampering detection
    - ContentDetector identifies cuts based on visual difference metrics

    Args:
        video_path: Path to the source video file
        threshold: ContentDetector sensitivity; lower = detect more cuts
        min_scene_len: Minimum scene length in frames

    Returns:
        List of frame indices where scene cuts occur
    """
    video = open_video(video_path)

    scene_manager = SceneManager()
    scene_manager.add_detector(
        ContentDetector(threshold=threshold, min_scene_len=min_scene_len)
    )
    scene_manager.detect_scenes(video)

    scene_list = scene_manager.get_scene_list()

    scene_cuts = []
    for scene in scene_list:
        scene_cuts.append(scene[0].frame_num)

    return scene_cuts


def classify_changepoints(
    changepoints: list[int],
    scene_cuts: list[int],
    signal: np.ndarray,
    effect_threshold: float = 1.0,
    proximity: int = 5,
) -> list[dict]:
    """
    Classify changepoints as benign or tampered.

    Forensic Rationale:
    - Proximity-based filtering distinguishes natural scene cuts from splicing
    - Effect size quantifies confidence in change significance
    - Classification hierarchy:
      1. Scene cut proximity → likely benign
      2. Large effect size → candidate tamper boundary
      3. Otherwise → low confidence

    Args:
        changepoints: List of detected changepoint indices
        scene_cuts: List of scene cut frame indices
        signal: 1D block_var signal for effect size computation
        effect_threshold: Minimum effect size for tampering flag (default 0.8)
        proximity: Frames within which scene cut is considered proximity (default 5)

    Returns:
        List of classification dicts: {frame_index, effect_size, classification}
    """
    results = []

    for cp in changepoints:
        eff = effect_size(signal, cp)

        is_near_scene_cut = any(abs(cp - sc) <= proximity for sc in scene_cuts)

        if is_near_scene_cut:
            classification = "likely benign scene cut"
        elif abs(eff) > effect_threshold:
            classification = "candidate tamper boundary"
        else:
            classification = "low confidence"

        results.append(
            {
                "frame_index": int(cp),
                "effect_size": float(eff),
                "classification": classification,
            }
        )

    return results


def plot_temporal_ela(X: np.ndarray, changepoints: list[int], output_path: str) -> None:
    """
    Plot temporal ELA features with changepoint overlays.

    Forensic Rationale:
    - Visual inspection aids analysts in understanding tampering evidence
    - Four subplots show all ELA dimensions, enabling comprehensive review
    - Vertical lines at changepoints highlight suspicious boundaries

    Args:
        X: Normalized feature matrix (n_frames, 4)
        changepoints: List of changepoint indices to overlay
        output_path: Path to save the PNG output
    """
    feature_names = ["mean_err", "std_err", "hf_energy", "block_var"]
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    for i, (ax, name, color) in enumerate(zip(axes, feature_names, colors)):
        ax.plot(X[:, i], label=name, color=color, linewidth=1)
        ax.set_ylabel(name)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

        for cp in changepoints:
            ax.axvline(x=cp, color="red", linestyle="--", alpha=0.7, linewidth=1.5)

    axes[-1].set_xlabel("Frame Index")
    fig.suptitle("Temporal ELA Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _natural_sort_key(path: str) -> tuple:
    """
    Sort key function for natural (human) ordering of frame filenames.

    Ensures frame_2.png sorts before frame_10.png, etc.

    Args:
        path: File path to extract sort key from

    Returns:
        Tuple of integers and strings for natural sorting
    """
    name = Path(path).stem
    return tuple(
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"([0-9]+)", name)
    )


def run_temporal_ela_pipeline(
    frame_dir: str,
    video_path: str,
    output_dir: str,
    jpeg_quality: int = 90,
    changepoint_penalty: float = 5.0,
    scene_threshold: float = 27,
    min_scene_len: int = 15,
    effect_threshold: float = 1.0,
) -> list[dict]:
    """
    Execute complete temporal ELA analysis pipeline.

    Forensic Rationale:
    - End-to-end analysis mirrors forensic workflow: extraction → analysis →
      classification → reporting
    - Natural sort ensures temporal order preservation
    - Scene cut cross-referencing reduces false positives
    - JSON report enables integration with other analysis modules

    Args:
        frame_dir: Directory containing extracted I-frames
        video_path: Path to original video file
        output_dir: Directory for output files (report, plot)
        jpeg_quality: JPEG quality for ELA computation (default 90)
        changepoint_penalty: Penalty for PELT changepoint detection
        scene_threshold: Scene-cut detector sensitivity
        min_scene_len: Minimum scene length in frames
        effect_threshold: Minimum |Cohen's d| to flag a tamper boundary

    Returns:
        List of classification results for each detected changepoint
    """
    frame_path = Path(frame_dir)

    if not frame_path.exists():
        raise ValueError(f"Frame directory does not exist: {frame_dir}")

    frame_files = sorted(
        frame_path.glob("frame_*.*"), key=lambda p: _natural_sort_key(str(p))
    )

    if not frame_files:
        raise ValueError(f"No frame files found in directory: {frame_dir}")

    frame_paths = [str(f) for f in frame_files]

    logger.info(f"Building feature matrix for {len(frame_paths)} frames...")
    X = build_feature_matrix(frame_paths, quality=jpeg_quality, progress_every=50)

    logger.info("Normalizing features...")
    X_norm = normalize_features(X)

    logger.info("Detecting changepoints...")
    block_var_signal = X[:, 3]
    changepoints = detect_changepoints(block_var_signal, penalty=changepoint_penalty)

    logger.info(f"Detected {len(changepoints)} changepoints")

    logger.info("Detecting scene cuts...")
    scene_cuts = detect_scene_cuts(
        video_path,
        threshold=scene_threshold,
        min_scene_len=min_scene_len,
    )

    logger.info(f"Found {len(scene_cuts)} scene cuts")

    logger.info("Classifying changepoints...")
    classifications = classify_changepoints(
        changepoints,
        scene_cuts,
        block_var_signal,
        effect_threshold=effect_threshold,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Generating temporal plot...")
    plot_temporal_ela(X_norm, changepoints, str(output_path / "ela_temporal.png"))

    report = {
        "metadata": {
            "n_frames": len(frame_paths),
            "jpeg_quality": jpeg_quality,
            "changepoint_penalty": changepoint_penalty,
        },
        "changepoints": classifications,
    }

    report_path = output_path / "ela_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Report saved to: {report_path}")

    return classifications


def main():
    """CLI entry point for temporal ELA analysis."""
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Temporal Error Level Analysis for video frame tamper detection"
    )
    parser.add_argument(
        "--frame-dir",
        required=True,
        help="Directory containing extracted I-frames",
    )
    parser.add_argument(
        "--video-path",
        required=True,
        help="Path to original video file",
    )
    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Output directory for reports and plots (default: ./output)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=90,
        help="JPEG quality for ELA computation (default: 90)",
    )
    parser.add_argument(
        "--penalty",
        type=float,
        default=5.0,
        help="Changepoint penalty parameter (default: 5.0)",
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=27,
        help="Scene-cut detector sensitivity; lower detects more cuts (default: 27)",
    )
    parser.add_argument(
        "--min-scene-len",
        type=int,
        default=15,
        help="Minimum scene length in frames (default: 15)",
    )
    parser.add_argument(
        "--effect-threshold",
        type=float,
        default=1.0,
        help="Minimum |Cohen's d| to flag a tamper boundary (default: 1.0)",
    )

    args = parser.parse_args()

    run_temporal_ela_pipeline(
        frame_dir=args.frame_dir,
        video_path=args.video_path,
        output_dir=args.output_dir,
        jpeg_quality=args.quality,
        changepoint_penalty=args.penalty,
        scene_threshold=args.scene_threshold,
        min_scene_len=args.min_scene_len,
        effect_threshold=args.effect_threshold,
    )


if __name__ == "__main__":
    main()
