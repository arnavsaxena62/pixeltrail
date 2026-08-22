"""
Sensor Pattern Noise (SPN/PRNU) analysis for video frame authenticity verification.

This module wraps the `prnu-python` library (Bondi, Bestagini, Bonettini -
Politecnico di Milano, 2018) which implements the Fridrich/Lukas/Chen sensor
fingerprinting method (reference MATLAB implementation: Binghamton University
camera fingerprint toolkit).

Forensic Rationale:
- Every digital image sensor imposes a unique, fixed pattern of defects known as
  the Photo-Response Non-Uniformity (PRNU) noise.
- The PRNU fingerprint is (practically) camera-unique and survives recompression
  unless the signal is destroyed by heavy lossy compression (e.g. YouTube).
- By extracting the PRNU residual of each video frame and correlating it against
  a reference fingerprint built from known same-source frames, spliced or
  foreign frames can be identified as statistical outliers.

Implementation note:
- Function names and usage patterns are confirmed against prnu-python's
  `example.py` (Bondi, Bestagini, Bonettini - Politecnico di Milano, 2018)
  rather than assumed from documentation, since the repo ships no separate API
  docs beyond that example script.
- PRNU extraction is NOT reimplemented here; the library's actual functions
  (`extract_multiple_aligned`, `extract_single`, `cut_ctr`, `crosscorr_2d`,
  `pce`, `aligned_cc`) are called directly.

Scope: This module handles SPN/PRNU only. Error Level Analysis / compression
artifact analysis lives in the separate `ela.py` module.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from PIL import Image

from log_utils import get_logger, setup_logging

logger = get_logger(__name__)

# NOTE: The prnu-python requirements.txt currently pins numpy==1.23.5, which
# conflicts with this project's numpy>=2.4.6. The pin is deliberately NOT
# installed; functions.py is verified to be compatible with modern numpy.
# Older versions of the repo listed `numba` as a dependency; that pin may need
# adjusting for modern Python if you check out an old commit.


def ensure_prnu_library(vendor_dir: str = "./vendor/prnu-python") -> None:
    """
    Ensure the prnu-python library is importable, cloning it if necessary.

    The prnu-python project has no setup.py and cannot be installed from PyPI
    or via `pip install git+...`, so it must be cloned into a vendor subfolder
    and imported as a local module.

    Forensic Rationale:
    - Deterministic reproducibility of the extraction implementation matters in
      forensics, hence pinning to a specific vendored checkout.

    Args:
        vendor_dir: Directory where the repo should be cloned (default:
            ./vendor/prnu-python).

    Raises:
        RuntimeError: If `prnu` is not importable and the git clone fails
            (e.g. no network), directing the user to clone manually.

    Returns:
        None
    """
    try:
        import prnu

        return
    except ImportError:
        pass

    vendor = Path(vendor_dir).expanduser().resolve()
    if vendor.exists():
        sys.path.insert(0, str(vendor))
        _patch_numpy2_compat(vendor)
        try:
            import prnu

            return
        except ImportError as exc:
            raise RuntimeError(
                f"Found {vendor_dir} on disk but the `prnu` module is not "
                f"importable from it. Delete the directory and re-run, or clone "
                f"manually. Original error: {exc}"
            ) from exc

    try:
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/polimi-ispl/prnu-python.git",
                str(vendor),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RuntimeError(
            "Failed to clone the prnu-python library (no network?). "
            f"Please manually clone it into {vendor_dir}:\n"
            "  git clone https://github.com/polimi-ispl/prnu-python.git "
            f"{vendor_dir}\n"
            f"Original error: {exc}"
        ) from exc

    if not vendor.exists():
        raise RuntimeError(
            f"prnu-python clone reported success but {vendor_dir} was not found."
        )

    sys.path.insert(0, str(vendor))
    _patch_numpy2_compat(vendor)
    try:
        import prnu  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"Cloned prnu-python into {vendor_dir} but the `prnu` module is "
            f"still not importable. Check the checkout. Original error: {exc}"
        ) from exc


def _patch_numpy2_compat(vendor: Path) -> None:
    """
    Apply a minimal compatibility patch to the vendored prnu-python source.

    prnu-python was written against numpy 1.x where arithmetic such as
    `-1 * (uint8_array - 252) ** 2` silently wrapped. Under numpy 2.x this
    raises `OverflowError: Python integer -1 out of bounds for uint8`, breaking
    `inten_scale`. We rewrite that expression to compute in float64 so the
    numeric result is unchanged.

    This is a compatibility fix, NOT a reimplementation of PRNU extraction -
    the library's algorithms are still called verbatim. It is idempotent and
    applies automatically whenever the vendor checkout is (re)created.

    Args:
        vendor: Root of the cloned prnu-python repository.

    Returns:
        None
    """
    functions_path = vendor / "prnu" / "functions.py"
    if not functions_path.exists():
        return

    original = functions_path.read_text()
    old_line = "    out = np.exp(-1 * (im - T) ** 2 / v)"
    new_line = "    out = np.exp(-1.0 * (im.astype(np.float64) - T) ** 2 / v)"

    if old_line in original:
        patched = original.replace(old_line, new_line)
        functions_path.write_text(patched)
        logger.info("Applied numpy 2.x compatibility patch to prnu-python/functions.py")


# The library has no setup.py and is not pip-installable (PyPI / git+https).
# It must be vendored and imported as a local module. On ImportError we clone
# it into vendor_dir and add it to sys.path before retrying. This guarded import
# runs at module load, after ensure_prnu_library is defined.
try:
    import prnu
except ImportError:
    ensure_prnu_library()
    import prnu


def load_and_align_frames(
    frame_paths: list[str], crop_size: tuple[int, int, int] = (512, 512, 3)
) -> list[np.ndarray]:
    """
    Load frames from disk and center-crop them to a common fixed size.

    Alignment is REQUIRED because `extract_multiple_aligned` / `extract_single`
    expect every input image to share identical dimensions; otherwise residuals
    cannot be meaningfully stacked or correlated.

    Validation mirrors prnu-python's own example.py pattern: images must be
    np.uint8 and 3-channel RGB, otherwise the frame is skipped with a warning.

    Forensic Rationale:
    - Center-cropping removes frame borders that may contain overlaid metadata
      or letterboxing which would contaminate the PRNU residual.

    Args:
        frame_paths: Paths to frame image files (in temporal order).
        crop_size: Center-crop dimensions (height, width, channels). Default
            (512, 512, 3).

    Returns:
        List of aligned uint8 RGB arrays of shape crop_size.
    """
    aligned: list[np.ndarray] = []
    for frame_path in frame_paths:
        im = Image.open(frame_path)
        im_arr = np.asarray(im)
        if im_arr.dtype != np.uint8:
            logger.warning(
                f"Error while reading image: {frame_path} (dtype {im_arr.dtype}), skipping"
            )
            continue
        if im_arr.ndim != 3:
            logger.warning(
                f"Error while reading image: {frame_path} (ndim {im_arr.ndim}, not RGB), skipping"
            )
            continue
        im_aligned = prnu.cut_ctr(im_arr, crop_size)
        aligned.append(im_aligned)
    return aligned


def build_reference_fingerprint(
    frame_paths: list[str], crop_size: tuple[int, int, int] = (512, 512, 3)
) -> np.ndarray:
    """
    Build an averaged PRNU reference fingerprint from multiple same-source frames.

    Forensic Rationale:
    - Averaging the noise residual over many frames of the same camera boosts
      the stable PRNU term while suppressing the random image content, yielding
      a reliable fingerprint of the sensor.

    Args:
        frame_paths: Paths to frames that are known to originate from the source
            camera being fingerprinted.
        crop_size: Center-crop dimensions applied by load_and_align_frames.

    Returns:
        Averaged PRNU fingerprint array (H, W) of dtype float32.
    """
    imgs = load_and_align_frames(frame_paths, crop_size)
    if not imgs:
        raise ValueError("No valid frames available to build a reference fingerprint")
    return prnu.extract_multiple_aligned(imgs, processes=cpu_count())


def extract_residuals_batch(
    frame_paths: list[str], crop_size: tuple[int, int, int] = (512, 512, 3)
) -> tuple[list[str], np.ndarray]:
    """
    Extract PRNU noise residuals for a batch of frames in parallel.

    Uses `multiprocessing.Pool(cpu_count())` with `pool.map(prnu.extract_single,
    imgs)` and `np.stack(w, 0)`, mirroring prnu-python's example.py. Parallelism
    is essential because single-frame extraction is CPU-heavy.

    Forensic Rationale:
    - The noise residual isolates the sensor fingerprint present in each frame,
      which is what we correlate against the reference fingerprint.

    Args:
        frame_paths: Paths to frames to extract residuals from.
        crop_size: Center-crop dimensions applied by load_and_align_frames.

    Returns:
        Tuple of:
        - valid_frame_paths: Frames that survived alignment validation (in
          original order), so their indices stay in sync with the residuals.
        - residual_array: Stacked residuals of shape (n_valid, H, W), float32.
    """
    aligned: list[np.ndarray] = []
    valid_paths: list[str] = []
    for frame_path in frame_paths:
        im = Image.open(frame_path)
        im_arr = np.asarray(im)
        if im_arr.dtype != np.uint8:
            logger.warning(
                f"Error while reading image: {frame_path} (dtype {im_arr.dtype}), skipping"
            )
            continue
        if im_arr.ndim != 3:
            logger.warning(
                f"Error while reading image: {frame_path} (ndim {im_arr.ndim}, not RGB), skipping"
            )
            continue
        aligned.append(prnu.cut_ctr(im_arr, crop_size))
        valid_paths.append(frame_path)

    if not aligned:
        raise ValueError("No valid frames available for residual extraction")

    pool = Pool(cpu_count())
    try:
        w = pool.map(prnu.extract_single, aligned)
    finally:
        pool.close()
        pool.join()

    residuals = np.stack(w, 0)
    return valid_paths, residuals


def score_frame_against_fingerprint(
    fingerprint: np.ndarray, residual: np.ndarray
) -> dict:
    """
    Score a single frame residual against the reference fingerprint.

    Two complementary metrics are returned:
    - ncc: Normalized cross-correlation (NCC), the aligned correlation between
      fingerprint and residual. Robust but depends on global signal strength.
    - pce: Peak-to-Correlation-Energy ratio. A sharp isolated peak indicates a
      true fingerprint match even at low absolute correlation.

    NOTE: pce() requires the 2D cross-correlation surface (output of
    `crosscorr_2d`) as input, NOT the raw arrays directly - confirmed from
    example.py usage. aligned_cc returns both 'cc' and 'ncc'; we use the true
    normalized 'ncc' value (extracted as a scalar from the (1,1) batch result).

    Forensic Rationale:
    - NCC measures overall fingerprint agreement; PCE measures how distinctively
      the correlation peaks above the surrounding correlation floor. A spliced
      frame typically shows both a low NCC and a low/ambiguous PCE.

    Args:
        fingerprint: Reference fingerprint array (H, W), float32.
        residual: Single-frame noise residual array (H, W), float32.

    Returns:
        Dict {'ncc': float, 'pce': float}.
    """
    cc2d = prnu.crosscorr_2d(fingerprint, residual)
    pce_result = prnu.pce(cc2d)
    pce = float(pce_result["pce"])

    ncc = float(
        prnu.aligned_cc(fingerprint[np.newaxis], residual[np.newaxis])["ncc"][0, 0]
    )

    return {"ncc": ncc, "pce": pce}


def score_frames_against_fingerprint(
    frame_paths: list[str],
    fingerprint: np.ndarray,
    crop_size: tuple[int, int, int] = (512, 512, 3),
    progress_every: int = 25,
) -> dict:
    """
    Score every frame in a batch against the reference fingerprint.

    Forensic Rationale:
    - Produces a per-frame time series of (ncc, pce) that downstream outlier
      detection (and the separate orchestration/temporal modules) consume.

    Args:
        frame_paths: Frame paths in temporal order.
        fingerprint: Reference fingerprint array.
        crop_size: Center-crop dimensions applied during residual extraction.
        progress_every: Print progress every N frames (PRNU extraction is
            CPU-heavy; the library itself uses multiprocessing).

    Returns:
        Dict mapping frame_path -> {'ncc': float, 'pce': float}. Frames dropped
        during alignment validation are absent, keeping indices in sync.
    """
    valid_paths, residuals = extract_residuals_batch(frame_paths, crop_size)

    scores: dict[str, dict] = {}
    n_frames = len(valid_paths)
    for idx, (frame_path, residual) in enumerate(zip(valid_paths, residuals)):
        if (idx + 1) % progress_every == 0:
            logger.info(f"Scored frame {idx + 1}/{n_frames}: {Path(frame_path).name}")
        scores[frame_path] = score_frame_against_fingerprint(fingerprint, residual)

    return scores


def detect_source_inconsistency(
    scores: dict,
    ncc_threshold: float = 0.01,
    pce_threshold: float = 60.0,
    mad_k: float = 3.0,
    baseline: dict | None = None,
) -> list[dict]:
    """
    Flag frames whose (ncc, pce) scores are inconsistent with the majority.

    Uses two complementary checks, OR'd together:
    1. Robust median/MAD outlier: score below median - k*MAD.
    2. Adaptive absolute floor: score more than k*std below the video's own
       compression-survival baseline (when supplied), else the hard-coded
       ncc_threshold / pce_threshold.

    Threshold rationale:
    - The absolute NCC/PCE floors exist to catch a frame with effectively no
      source signal. But hard-coded floors (ncc<0.01, pce<60) are tuned for
      clean, uncompressed footage. YouTube-grade recompression of a low-res,
      old video crushes the PRNU signal so that even genuine frames score near
      the noise floor - in that case a fixed absolute floor over-flags the
      entire clip (observed: 63% of authentic frames flagged).
    - So when a compression-survival baseline measured on the same video is
      available, the absolute floors are rescaled relative to that measured
      signal (mean - k*std). Genuine frames cluster near the baseline and are
      spared; only frames that plunge well below the video's typical signal -
      or that fail the robust relative (median - k*MAD) check - are flagged.
    - The robust median/MAD relative check stays primary: it is invariant to the
      globally-weak signal of a heavily-compressed video.

    Forensic Rationale:
    - Genuine source-consistent frames form a tight cluster of high scores; any
      frame spliced from another camera falls well outside that cluster.
    - MAD (median absolute deviation) is preferred over mean/std because it is
      robust to the very outliers we are searching for.

    Args:
        scores: Output of score_frames_against_fingerprint.
        ncc_threshold: Absolute NCC floor used when no baseline is supplied.
        pce_threshold: Absolute PCE floor used when no baseline is supplied.
        mad_k: Number of MADs (or stds of the baseline) below the median/mean to
            flag as an outlier.
        baseline: Optional compression-survival dict from
            estimate_compression_survival, used to derive adaptive absolute
            floors from the video's own measured signal.

    Returns:
        List of dicts: {frame_path, ncc, pce, is_outlier, reason}.
    """
    if not scores:
        return []

    if baseline is not None:
        ncc_floor = float(baseline["mean_ncc"]) - mad_k * float(baseline["std_ncc"])
        pce_floor = float(baseline["mean_pce"]) - mad_k * float(baseline["std_pce"])
    else:
        ncc_floor = ncc_threshold
        pce_floor = pce_threshold

    ncc_vals = np.array([s["ncc"] for s in scores.values()])
    pce_vals = np.array([s["pce"] for s in scores.values()])

    med_ncc = float(np.median(ncc_vals))
    med_pce = float(np.median(pce_vals))
    mad_ncc = float(np.median(np.abs(ncc_vals - med_ncc)))
    mad_pce = float(np.median(np.abs(pce_vals - med_pce)))

    outliers: list[dict] = []
    for frame_path, score in scores.items():
        ncc = score["ncc"]
        pce = score["pce"]

        reasons = []
        if ncc < med_ncc - mad_k * mad_ncc:
            reasons.append("ncc below median - k*MAD")
        if pce < med_pce - mad_k * mad_pce:
            reasons.append("pce below median - k*MAD")
        if ncc < ncc_floor:
            reasons.append(f"ncc below adaptive absolute floor {ncc_floor:.4f}")
        if pce < pce_floor:
            reasons.append(f"pce below adaptive absolute floor {pce_floor:.2f}")

        is_outlier = len(reasons) > 0
        outliers.append(
            {
                "frame_path": frame_path,
                "ncc": ncc,
                "pce": pce,
                "is_outlier": is_outlier,
                "reason": "; ".join(reasons) if is_outlier else "consistent",
            }
        )

    return outliers


def estimate_compression_survival(
    sample_frame_paths: list[str],
    fingerprint: np.ndarray,
    crop_size: tuple[int, int, int] = (512, 512, 3),
) -> dict:
    """
    Calibrate against a same-source sample before outlier detection.

    Forensic Rationale:
    - YouTube's aggressive recompression can destroy the PRNU signal entirely,
      making every frame score near the noise floor. Running detection blindly
      in that case produces garbage. This pre-check measures whether the
      fingerprint survived in a presumed-consistent sample of the SAME video.

    Args:
        sample_frame_paths: Random sample of frames from the presumed-consistent
            test video.
        fingerprint: Reference fingerprint built from the source camera.
        crop_size: Center-crop dimensions (must match the fingerprint's,
            otherwise residuals cannot be correlated).

    Returns:
        Dict: {mean_ncc, std_ncc, mean_pce, std_pce, fingerprint_likely_usable}.
        fingerprint_likely_usable is False when mean_pce is near the noise floor.
    """
    if not sample_frame_paths:
        return {
            "mean_ncc": 0.0,
            "std_ncc": 0.0,
            "mean_pce": 0.0,
            "std_pce": 0.0,
            "fingerprint_likely_usable": False,
        }

    sample_scores = score_frames_against_fingerprint(
        sample_frame_paths, fingerprint, crop_size=crop_size
    )

    ncc_vals = np.array([s["ncc"] for s in sample_scores.values()])
    pce_vals = np.array([s["pce"] for s in sample_scores.values()])

    mean_ncc = float(np.mean(ncc_vals))
    std_ncc = float(np.std(ncc_vals))
    mean_pce = float(np.mean(pce_vals))
    std_pce = float(np.std(pce_vals))

    # TUNABLE HEURISTIC, not a hard rule: a mean PCE below ~20 is a commonly
    # cited weak-detection threshold in the PRNU literature, near the noise
    # floor. The exact value depends on sensor, illumination and compression.
    fingerprint_likely_usable = mean_pce >= 20.0

    return {
        "mean_ncc": mean_ncc,
        "std_ncc": std_ncc,
        "mean_pce": mean_pce,
        "std_pce": std_pce,
        "fingerprint_likely_usable": fingerprint_likely_usable,
    }


def plot_score_timeline(scores: dict, outliers: list[dict], output_path: str) -> None:
    """
    Plot the NCC and PCE score timelines, highlighting outlier frames.

    Forensic Rationale:
    - Visual inspection lets an analyst confirm that flagged frames form a
      coherent cluster rather than isolated noise.

    Args:
        scores: Output of score_frames_against_fingerprint (ordered).
        outliers: Output of detect_source_inconsistency.
        output_path: Destination PNG path.

    Returns:
        None
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame_paths = list(scores.keys())
    ncc_vals = [scores[p]["ncc"] for p in frame_paths]
    pce_vals = [scores[p]["pce"] for p in frame_paths]
    outlier_indices = {i for i, o in enumerate(outliers) if o["is_outlier"]}

    x = np.arange(len(frame_paths))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(x, ncc_vals, color="#3498db", linewidth=1, label="NCC")
    axes[0].set_ylabel("Normalized Cross-Correlation (NCC)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(x, pce_vals, color="#2ecc71", linewidth=1, label="PCE")
    axes[1].set_ylabel("Peak-to-Correlation-Energy (PCE)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    for i in outlier_indices:
        axes[0].axvline(x=i, color="red", linestyle="--", alpha=0.6, linewidth=1.2)
        axes[1].axvline(x=i, color="red", linestyle="--", alpha=0.6, linewidth=1.2)

    axes[-1].set_xlabel("Frame Index")
    fig.suptitle("SPN / PRNU Frame Authenticity Scores", fontsize=14, fontweight="bold")
    fig.tight_layout()

    parent = Path(output_path).parent
    if parent:
        parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _natural_sort_key(path: str) -> tuple:
    """
    Natural (human) ordering of frame filenames (frame_2 before frame_10).

    Args:
        path: File path to derive a sort key from.

    Returns:
        Tuple of ints/strings usable as a sort key.
    """
    import re

    name = Path(path).stem
    return tuple(
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"([0-9]+)", name)
    )


def run_spn_pipeline(
    reference_frame_paths: list[str],
    test_frame_paths: list[str],
    output_dir: str,
    crop_size: tuple[int, int, int] = (512, 512, 3),
) -> dict:
    """
    Orchestrate the complete SPN/PRNU authenticity analysis.

    Steps:
    1. Ensure the prnu library is available.
    2. Build the reference fingerprint from same-source frames.
    3. Run the compression-survival pre-check on a sample of the test video.
    4. Score every test frame against the fingerprint.
    5. Detect source inconsistencies.
    6. Plot and save a JSON report.

    Forensic Rationale:
    - Keeps all PRNU evidence (scores, calibration, outliers, confidence) in a
      single machine-readable report that the separate orchestration script
      combines with temporal ELA results.

    Args:
        reference_frame_paths: Known same-source frames for fingerprinting.
        test_frame_paths: Frames to verify.
        output_dir: Directory for the report and plot.
        crop_size: Center-crop dimensions.

    Returns:
        Full report dict.
    """
    ensure_prnu_library()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Building reference fingerprint...")
    fingerprint = build_reference_fingerprint(reference_frame_paths, crop_size)
    logger.info(f"Fingerprint built, shape={fingerprint.shape}")

    sample_size = max(1, min(10, len(test_frame_paths) // 5))
    sample_paths = random.sample(test_frame_paths, sample_size)
    logger.info(
        f"Compression-survival pre-check on {len(sample_paths)} sampled frames..."
    )
    survival = estimate_compression_survival(
        sample_paths, fingerprint, crop_size=crop_size
    )
    logger.info(
        "  mean_ncc={:.4f} mean_pce={:.1f} fingerprint_likely_usable={}".format(
            survival["mean_ncc"],
            survival["mean_pce"],
            survival["fingerprint_likely_usable"],
        )
    )

    logger.info(f"Scoring {len(test_frame_paths)} frames against fingerprint...")
    scores = score_frames_against_fingerprint(test_frame_paths, fingerprint, crop_size)

    logger.info("Detecting source inconsistencies...")
    outliers = detect_source_inconsistency(scores, baseline=survival)
    n_outliers = sum(1 for o in outliers if o["is_outlier"])
    logger.warning(f"Flagged {n_outliers}/{len(outliers)} frames as outliers")

    plot_path = out / "spn_timeline.png"
    plot_score_timeline(scores, outliers, str(plot_path))

    if survival["fingerprint_likely_usable"]:
        confidence = "high"
    else:
        confidence = "low - fingerprint may not have survived compression"

    report = {
        "metadata": {
            "n_reference_frames": len(reference_frame_paths),
            "n_test_frames": len(test_frame_paths),
            "n_scored_frames": len(scores),
            "crop_size": list(crop_size),
            "compression_survival": survival,
        },
        "confidence": confidence,
        "scores": scores,
        "outliers": outliers,
        "plot_path": str(plot_path),
    }

    report_path = out / "spn_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Report saved to: {report_path}")
    return report


def _collect_frames(frame_dir: str) -> list[str]:
    """
    Enumerate image frames in a directory, naturally sorted.

    Args:
        frame_dir: Directory containing frame images.

    Returns:
        Naturally sorted list of absolute frame paths.

    Raises:
        ValueError: If the directory does not exist or contains no images.
    """
    directory = Path(frame_dir)
    if not directory.is_dir():
        raise ValueError(f"Frame directory does not exist: {frame_dir}")

    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in extensions:
        files.extend(directory.glob(ext))
        files.extend(directory.glob(ext.upper()))

    if not files:
        raise ValueError(f"No image frames found in directory: {frame_dir}")

    return [str(p) for p in sorted(files, key=lambda p: _natural_sort_key(str(p)))]


def main() -> None:
    """CLI entry point for SPN/PRNU frame authenticity analysis."""
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Sensor Pattern Noise (SPN/PRNU) frame authenticity verification"
    )
    parser.add_argument(
        "--reference-dir",
        required=True,
        help="Frames to build the camera fingerprint from",
    )
    parser.add_argument(
        "--test-dir", required=True, help="Frames to test against the fingerprint"
    )
    parser.add_argument(
        "--output-dir", default="./output", help="Output directory (default: ./output)"
    )
    parser.add_argument(
        "--vendor-dir",
        default="./vendor/prnu-python",
        help="Vendor directory for the prnu-python clone (default: ./vendor/prnu-python)",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=512,
        help="Center-crop edge (applied as (crop_size, crop_size, 3)) (default: 512)",
    )
    args = parser.parse_args()

    crop_size = (args.crop_size, args.crop_size, 3)

    # Vendor path must be set before the library is imported; pass it explicitly.
    if not _prnu_available():
        ensure_prnu_library(args.vendor_dir)

    reference_frames = _collect_frames(args.reference_dir)
    test_frames = _collect_frames(args.test_dir)

    run_spn_pipeline(reference_frames, test_frames, args.output_dir, crop_size)


def _prnu_available() -> bool:
    """Return whether the prnu module is importable right now."""
    import importlib.util

    return importlib.util.find_spec("prnu") is not None


if __name__ == "__main__":
    main()
