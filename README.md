# forensicspbl

An end-to-end video forensics pipeline for detecting frame tampering, splicing,
and source inconsistencies in videos (e.g. YouTube downloads).

## Overview

The pipeline combines two complementary forensic techniques and cross-checks
their results:

- **Temporal Error Level Analysis (ELA)** — detects compression inconsistencies
  across frames that reveal recompression, splicing, or editing boundaries.
  Scene cuts are separated from artificial (tamper) boundaries using changepoint
  detection and effect-size thresholds.
- **Sensor Pattern Noise (SPN / PRNU)** — extracts the camera-unique
  Photo-Response Non-Uniformity fingerprint from frames and flags foreign/spliced
  frames as statistical outliers relative to a reference built from the video's
  own leading frames.

The two analyses are fused (`main.fuse_analyses`) so that a video found fully
SPN source-consistent downgrades standalone-ELA tamper flags, reducing false
positives.

## Modules

- `main.py` — CLI entrypoint and analysis fusion.
- `download.py` — download a remote video (YouTube) via `yt-dlp`.
- `frame_extractor.py` — extract frames from a video using `av`/`ffmpeg`.
- `ela.py` — temporal ELA pipeline and scene/tamper boundary detection.
- `spn.py` — PRNU/SPN fingerprint extraction and outlier detection (wraps
  `prnu-python`).
- `log_utils.py` — shared Rich-formatted logging.

## Requirements

- Python >= 3.11
- `ffmpeg` available on PATH (used by the frame extractor)

Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

## Usage

Analyze a local video:

```bash
python main.py --video path/to/video.mp4 --output-dir ./output
```

Or download and analyze a remote video:

```bash
python main.py --url "https://www.youtube.com/watch?v=..." --output-dir ./output
```

### Key options

| Flag | Default | Description |
| --- | --- | --- |
| `--video` | — | Local video path to analyze |
| `--url` | — | Remote video URL to download |
| `--output-dir` | `./output` | Root output directory |
| `--interval` | `1` | Frame subsampling interval for extraction |
| `--spn-crop-size` | `512` | SPN center-crop edge |
| `--spn-reference-ratio` | `0.2` | Fraction of leading frames used as SPN reference |
| `--ela-quality` | `90` | JPEG quality for ELA |
| `--ela-penalty` | `5.0` | ELA changepoint penalty |
| `--ela-scene-threshold` | `27` | ELA scene-cut sensitivity (lower = more cuts) |
| `--ela-min-scene-len` | `15` | Minimum scene length in frames |
| `--ela-effect-threshold` | `1.0` | Min \|Cohen's d\| to flag a tamper boundary |

## Output

Results are written to `output/<video_name>/`:

- `pipeline_report.json` — combined report and verdict.
- `ela/ela_report.json`, `ela/ela_temporal.png` — ELA results and timeline plot.
- `spn/spn_report.json`, `spn/spn_timeline.png` — SPN results and outlier plot.

The verdict is one of `consistent` or `review required`.

## Forensic caveats

- The SPN analysis is **self-referential**: it uses the video's own leading
  frames as the reference, so it cannot detect whole-video source spoofing.
- PRNU fingerprints degrade under heavy recompression (e.g. YouTube uploads); a
  weak fingerprint lowers confidence rather than producing a definitive result.
- This tool is for investigative triage, not court-grade proof. Manual review of
  flagged boundaries is always recommended.
