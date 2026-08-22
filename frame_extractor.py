import os
import shutil
import subprocess
from pathlib import Path

import av
import cv2
import numpy as np

from log_utils import get_logger, setup_logging

logger = get_logger(__name__)


def _has_ffmpeg() -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def _extract_with_ffmpeg(video_path: str, interval: int, out_dir: str) -> int:
    temp_dir = out_dir + "_temp"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-skip_frame",
                "nokey",
                "-vsync",
                "0",
                f"{temp_dir}/frame_%06d.jpg",
            ],
            capture_output=True,
            text=True,
        )
    except Exception:
        return 0

    if not os.path.exists(temp_dir):
        return 0

    frames = sorted(Path(temp_dir).glob("frame_*.jpg"))

    count = 0
    for idx, frame_path in enumerate(frames):
        if idx % interval == 0:
            new_name = f"frame_{count:03d}.jpg"
            shutil.copy(frame_path, os.path.join(out_dir, new_name))
            count += 1

    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    return count


def _extract_with_av(video_path: str, interval: int, out_dir: str) -> int:
    container = av.open(video_path)
    stream = container.streams.video[0]

    count = 0
    for frame in container.decode(stream):
        if frame.key_frame:
            img = frame.to_image()
            img_np = np.array(img)
            bgr_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            if count % interval == 0:
                frame_idx = count // interval
                frame_name = f"frame_{frame_idx:03d}.jpg"
                cv2.imwrite(os.path.join(out_dir, frame_name), bgr_img)

            count += 1

    container.close()
    return (count + interval - 1) // interval if count > 0 else 0


def extract_frames(video_path: str, interval: int = 1) -> str:
    video_path = Path(video_path).resolve()
    video_name = video_path.stem
    out_dir = video_path.parent / video_name

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if interval < 1:
        interval = 1

    if _has_ffmpeg():
        _extract_with_ffmpeg(str(video_path), interval, str(out_dir))
    else:
        _extract_with_av(str(video_path), interval, str(out_dir))

    return str(out_dir)


if __name__ == "__main__":
    import sys

    setup_logging()
    if len(sys.argv) < 2:
        logger.error("Usage: python frame_extractor.py <video_path> [interval]")
        sys.exit(1)

    video = sys.argv[1]
    intvl = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    result = extract_frames(video, intvl)
    logger.info(f"Frames extracted to: {result}")
