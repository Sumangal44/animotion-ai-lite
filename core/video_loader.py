"""Streaming frame-by-frame video loader and metadata inspector."""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from utils.config import (
    DIMENSION_MULTIPLE,
    MAX_OUTPUT_HEIGHT,
    MAX_OUTPUT_WIDTH,
    SUPPORTED_VIDEO_EXTENSIONS,
)


@dataclass(frozen=True)
class VideoMetadata:
    """Probed properties of an input video file."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str
    has_audio: bool
    audio_codec: Optional[str]


def validate_video_path(video_path: str | Path) -> Path:
    """Validate that the file exists, is non-empty, and uses a supported container."""
    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Video file is empty: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. Supported formats: {supported}"
        )
    return path


def _parse_fraction(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    if "/" in value:
        num, den = value.split("/", 1)
        try:
            n_val = float(num)
            d_val = float(den)
            return n_val / d_val if d_val > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def _extract_rotation(video_stream: dict) -> int:
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            pass
    for side in video_stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return int(round(float(side["rotation"]))) % 360
            except (TypeError, ValueError):
                pass
    return 0


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Inspect video metadata via ffprobe with OpenCV fallback, never loading frames."""
    path = validate_video_path(video_path)

    width = 0
    height = 0
    fps = 0.0
    frame_count = 0
    duration_sec = 0.0
    codec = "unknown"
    has_audio = False
    audio_codec: Optional[str] = None

    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,tags:stream_side_data=rotation",
            "-of",
            "json",
            str(path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
        if result.returncode == 0 and result.stdout.strip():
            info = json.loads(result.stdout)
            streams = info.get("streams") or []
            fmt = info.get("format") or {}
            duration_sec = float(fmt.get("duration") or 0.0)

            for stream in streams:
                stype = stream.get("codec_type")
                if stype == "video" and width == 0:
                    w = int(stream.get("width") or 0)
                    h = int(stream.get("height") or 0)
                    rot = abs(_extract_rotation(stream))
                    if rot in (90, 270):
                        w, h = h, w
                    width, height = w, h
                    codec = str(stream.get("codec_name") or "unknown")
                    fps = _parse_fraction(stream.get("avg_frame_rate")) or _parse_fraction(
                        stream.get("r_frame_rate")
                    )
                    if stream.get("nb_frames") and str(stream["nb_frames"]).isdigit():
                        frame_count = int(stream["nb_frames"])
                elif stype == "audio" and not has_audio:
                    has_audio = True
                    audio_codec = str(stream.get("codec_name") or "audio")
    except Exception:
        pass

    # Fallback / supplement with OpenCV header properties
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    try:
        if width <= 0 or height <= 0:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_count <= 0:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    if fps <= 0 or fps > 240:
        fps = 24.0
    if duration_sec <= 0 and frame_count > 0:
        duration_sec = frame_count / fps
    if frame_count <= 0 and duration_sec > 0:
        frame_count = max(1, int(round(duration_sec * fps)))
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Could not determine valid video dimensions for: {path}")

    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        codec=codec,
        has_audio=has_audio,
        audio_codec=audio_codec,
    )


def _round_to_multiple(value: int, multiple: int = DIMENSION_MULTIPLE, minimum: int = 64) -> int:
    rounded = int(round(value / multiple)) * multiple
    return max(minimum, rounded)


def compute_target_dimensions(
    src_width: int,
    src_height: int,
    max_height: int = MAX_OUTPUT_HEIGHT,
    max_width: int = MAX_OUTPUT_WIDTH,
) -> Tuple[int, int]:
    """Compute aspect-preserving dimensions capped at <= 480p and aligned to 8px."""
    capped_height = min(max(64, int(max_height)), MAX_OUTPUT_HEIGHT)
    capped_width = min(max(64, int(max_width)), MAX_OUTPUT_WIDTH)

    scale = min(1.0, capped_height / float(src_height), capped_width / float(src_width))
    target_w = _round_to_multiple(int(round(src_width * scale)))
    target_h = _round_to_multiple(int(round(src_height * scale)))

    # Ensure rounding did not push above the hard cap
    while target_h > capped_height and target_h - DIMENSION_MULTIPLE >= 64:
        target_h -= DIMENSION_MULTIPLE
    while target_w > capped_width and target_w - DIMENSION_MULTIPLE >= 64:
        target_w -= DIMENSION_MULTIPLE

    return target_w, target_h


class VideoStreamLoader:
    """Context-managed sequential video frame reader that never caches frames in RAM."""

    def __init__(self, video_path: str | Path) -> None:
        self.metadata = probe_video(video_path)
        self._cap: Optional[cv2.VideoCapture] = None

    def __enter__(self) -> "VideoStreamLoader":
        self._cap = cv2.VideoCapture(str(self.metadata.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video stream: {self.metadata.path}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def iter_frames(
        self,
        max_height: int = MAX_OUTPUT_HEIGHT,
        target_fps: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[int, int, np.ndarray]]:
        """Yield one resized BGR frame at a time with real-time timestamp FPS sampling.

        Yields:
            (output_frame_index, estimated_total_output_frames, bgr_frame)
        """
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("VideoStreamLoader must be used inside a 'with' block.")

        src_fps = self.metadata.fps
        effective_fps = src_fps
        if target_fps is not None and 0 < target_fps < src_fps:
            effective_fps = float(target_fps)

        if self.metadata.duration_sec > 0:
            est_total = max(1, int(round(self.metadata.duration_sec * effective_fps)))
        elif self.metadata.frame_count > 0:
            est_total = max(
                1, int(round(self.metadata.frame_count * (effective_fps / src_fps)))
            )
        else:
            est_total = 1

        target_dims: Optional[Tuple[int, int]] = None
        src_idx = 0
        out_idx = 0
        next_sample_time = 0.0
        sample_interval = 1.0 / effective_fps
        downsample_fps = effective_fps < (src_fps - 1e-3)

        while True:
            if cancel_event is not None and cancel_event.is_set():
                break

            ok, frame = self._cap.read()
            if not ok or frame is None:
                break

            frame_time = src_idx / src_fps
            src_idx += 1

            if downsample_fps:
                # Keep real-time alignment when reducing FPS so audio stays synced
                if frame_time + (0.5 / src_fps) < next_sample_time:
                    del frame
                    continue
                while next_sample_time <= frame_time + (0.5 / src_fps):
                    next_sample_time += sample_interval

            if target_dims is None:
                h, w = frame.shape[:2]
                target_dims = compute_target_dimensions(w, h, max_height=max_height)

            out_w, out_h = target_dims
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                interp = (
                    cv2.INTER_AREA
                    if (out_w < frame.shape[1] or out_h < frame.shape[0])
                    else cv2.INTER_LINEAR
                )
                resized = cv2.resize(frame, (out_w, out_h), interpolation=interp)
                del frame
            else:
                resized = frame

            yield out_idx, max(est_total, out_idx + 1), resized
            out_idx += 1
