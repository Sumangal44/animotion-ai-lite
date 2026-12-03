"""FFmpeg audio detection and lossless video + original audio remuxing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Tuple

from utils.config import DEFAULT_CONFIG


def check_ffmpeg_available() -> Tuple[bool, str]:
    """Verify both ffmpeg and ffprobe executables are available in PATH."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if not ffmpeg_path or not ffprobe_path:
        return (
            False,
            "FFmpeg/FFprobe not found in PATH. Install on macOS via: brew install ffmpeg",
        )
    return True, f"FFmpeg ready ({ffmpeg_path})"


def has_audio_stream(video_path: Path) -> bool:
    """Return True if the source video contains at least one audio stream."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    return result.returncode == 0 and bool(result.stdout.strip())


def mux_audio_with_video(
    silent_video_path: Path,
    source_video_path: Path,
    output_path: Path,
    audio_bitrate: str = DEFAULT_CONFIG.audio_bitrate,
) -> Path:
    """Combine converted silent MP4 video with original source audio into final MP4.

    If the source video has no audio track, finalizes the MP4 with faststart metadata.
    """
    ok, msg = check_ffmpeg_available()
    if not ok:
        raise RuntimeError(msg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_has_audio = has_audio_stream(source_video_path)

    if source_has_audio:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_video_path),
            "-i",
            str(source_video_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_video_path),
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        err_tail = (result.stderr or "").strip()[-1000:]
        raise RuntimeError(f"FFmpeg audio muxing failed (exit {result.returncode}): {err_tail}")

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg produced an empty output file: {output_path}")

    return output_path
