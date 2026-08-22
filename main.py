import argparse
import json
from pathlib import Path

import download
import ela
import frame_extractor
import spn
from log_utils import get_logger, setup_logging

logger = get_logger(__name__)


def _collect_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end video forensics pipeline: download, extract frames, "
        "run ELA and SPN analysis"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="Remote video URL to download (e.g. YouTube)")
    src.add_argument("--video", help="Local video path to analyze")

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Root output directory (default: ./output)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=1,
        help="Frame subsampling interval for extraction (default: 1)",
    )
    parser.add_argument(
        "--spn-crop-size",
        type=int,
        default=512,
        help="SPN center-crop edge (default: 512)",
    )
    parser.add_argument(
        "--spn-reference-ratio",
        type=float,
        default=0.2,
        help="Fraction of leading frames used to build the SPN reference fingerprint "
        "(default: 0.2)",
    )
    parser.add_argument(
        "--ela-quality",
        type=int,
        default=90,
        help="JPEG quality for ELA computation (default: 90)",
    )
    parser.add_argument(
        "--ela-penalty",
        type=float,
        default=5.0,
        help="ELA changepoint penalty (default: 5.0)",
    )
    parser.add_argument(
        "--ela-scene-threshold",
        type=float,
        default=27,
        help="ELA scene-cut detector sensitivity; lower detects more cuts "
        "(default: 27)",
    )
    parser.add_argument(
        "--ela-min-scene-len",
        type=int,
        default=15,
        help="ELA minimum scene length in frames (default: 15)",
    )
    parser.add_argument(
        "--ela-effect-threshold",
        type=float,
        default=1.0,
        help="ELA minimum |Cohen's d| to flag a tamper boundary (default: 1.0)",
    )
    return parser.parse_args()


def fuse_analyses(ela_results: list[dict], spn_report: dict) -> dict:
    """
    Cross-check ELA changepoint flags against SPN source consistency.

    Forensic Rationale:
    - A video that SPN finds fully source-consistent (all frames from one sensor)
      cannot simultaneously contain frames spliced from a different camera.
      Being wholly recorded by one sensor is strong evidence against splicing,
      so standalone-ELA "tamper boundary" flags are downgraded in that case.

    Returns:
        Verdict dict with the ELA candidates re-classified under SPN consistency.
    """
    outliers = [o for o in spn_report["outliers"] if o["is_outlier"]]
    cs = spn_report["metadata"]["compression_survival"]
    source_consistent = len(outliers) == 0 and bool(cs["fingerprint_likely_usable"])

    fused = []
    for r in ela_results:
        rec = dict(r)
        if source_consistent and r["classification"] == "candidate tamper boundary":
            rec["classification"] = "low confidence - SPN consistent (manual review)"
        fused.append(rec)

    n_candidates_after = sum(
        1 for r in fused if r["classification"] == "candidate tamper boundary"
    )

    return {
        "source_consistent": source_consistent,
        "spn_outlier_count": len(outliers),
        "spn_confidence": spn_report["confidence"],
        "ela_candidate_count": len(ela_results),
        "ela_candidates_after_fusion": n_candidates_after,
        "ela_candidates": fused,
        "conclusion": (
            "consistent"
            if source_consistent and n_candidates_after == 0
            else "review required"
        ),
    }


def main() -> None:
    setup_logging()
    args = _collect_args()

    video_name = Path(args.video).stem if args.video else None
    work_root = Path(args.output_dir) / (video_name or "")

    if args.url:
        logger.info(f"Downloading video from {args.url}...")
        video_path = download.download_video(args.url, str(work_root / "raw"))
        logger.info(f"Downloaded to {video_path}")
    else:
        video_path = str(Path(args.video).resolve())
        logger.info(f"Using local video: {video_path}")

    work_root = Path(work_root)
    video_name = Path(video_path).stem

    logger.info("Extracting I-frames...")
    frame_dir = frame_extractor.extract_frames(video_path, args.interval)
    logger.info(f"Frames extracted to {frame_dir}")

    summary = {}

    logger.info("Running temporal ELA analysis...")
    ela_results = ela.run_temporal_ela_pipeline(
        frame_dir=frame_dir,
        video_path=video_path,
        output_dir=str(work_root / "ela"),
        jpeg_quality=args.ela_quality,
        changepoint_penalty=args.ela_penalty,
        scene_threshold=args.ela_scene_threshold,
        min_scene_len=args.ela_min_scene_len,
        effect_threshold=args.ela_effect_threshold,
    )
    summary["ela_changepoint_count"] = len(ela_results)

    logger.info("Running SPN/PRNU analysis...")
    all_frames = spn._collect_frames(frame_dir)

    from PIL import Image

    first = Image.open(all_frames[0])
    h, w = first.size[1], first.size[0]
    crop_edge = min(args.spn_crop_size, h, w)
    logger.info(f"SPN crop edge set to {crop_edge} (frame is {w}x{h})")

    n_ref = max(1, int(len(all_frames) * args.spn_reference_ratio))
    spn_report = spn.run_spn_pipeline(
        reference_frame_paths=all_frames[:n_ref],
        test_frame_paths=all_frames[n_ref:],
        output_dir=str(work_root / "spn"),
        crop_size=(crop_edge, crop_edge, 3),
    )
    summary["spn_outlier_count"] = sum(
        1 for o in spn_report["outliers"] if o["is_outlier"]
    )

    verdict = fuse_analyses(ela_results, spn_report)
    summary["conclusion"] = verdict["conclusion"]

    report = {
        "metadata": {
            "video_path": video_path,
            "frame_dir": frame_dir,
            "spn_reference_ratio": args.spn_reference_ratio,
            "spn_forensic_caveat": (
                "Self-referential SPN uses the video's own leading frames as the "
                "reference; it cannot detect whole-video source spoofing."
            ),
        },
        "summary": summary,
        "verdict": verdict,
        "ela_plot": str(work_root / "ela" / "ela_temporal.png"),
        "ela_report": str(work_root / "ela" / "ela_report.json"),
        "spn_plot": str(work_root / "spn" / "spn_timeline.png"),
        "spn_report": str(work_root / "spn" / "spn_report.json"),
    }

    report_path = work_root / "pipeline_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("Pipeline complete.")
    logger.info(f"Combined report: {report_path}")
    logger.info(
        f"Verdict: {verdict['conclusion']} "
        f"(source_consistent={verdict['source_consistent']}, "
        f"ela_candidates_after_fusion={verdict['ela_candidates_after_fusion']})"
    )
    logger.info(f"ELA results: {report['ela_report']} ({report['ela_plot']})")
    logger.info(f"SPN results: {report['spn_report']} ({report['spn_plot']})")


if __name__ == "__main__":
    main()
