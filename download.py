from pathlib import Path

import yt_dlp

from log_utils import get_logger, setup_logging

logger = get_logger(__name__)


def download_video(url: str, out_dir: str | None = None) -> str:
    """
    Download a video from ``url`` and return the saved file path.

    Args:
        url: Video URL (e.g. a YouTube link).
        out_dir: Optional directory to save into. Defaults to cwd.

    Returns:
        Path of the downloaded file.
    """
    if out_dir is None:
        outtmpl = "%(title)s.%(ext)s"
    else:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        outtmpl = str(Path(out_dir) / "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "best",
        "outtmpl": outtmpl,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    return str(ydl.prepare_filename(info))


if __name__ == "__main__":
    setup_logging()
    video_url = input("Enter the YouTube URL: ")
    logger.info("Downloading, please wait...")
    path = download_video(video_url)
    logger.info(f"Download completed successfully: {path}")
