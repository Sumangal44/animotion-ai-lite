"""Streaming FFmpeg MP4 video encoder writing one raw frame at a time."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import IO, Optional

import numpy as np

from core.audio import check_ffmpeg_available
from utils.config import DEFAULT_CONFIG


class StreamingVideoEncoder:
    """Streams sequential BGR uint8 frames directly to an FFmpeg H.264 process."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        crf: int = DEFAULT_CONFIG.video_crf,
        preset: str = DEFAULT_CONFIG.video_preset,
        tune: str = DEFAULT_CONFIG.video_tune,
    ) -> None:
        ok, msg = check_ffmpeg_available()
        if not ok:
            raise RuntimeError(msg)

        if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"Encoder requires positive even dimensions, got {width}x{height}")

        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.crf = int(crf)
        self.preset = preset
        self.tune = tune

        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._stderr_file: Optional[IO[bytes]] = None
        self._frames_written: int = 0
        self._closed: bool = False

    def __enter__(self) -> "StreamingVideoEncoder":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.abort()
        elif not self._closed:
            self.finish()

    def start(self) -> None:
        if self._proc is not None:
            return

        # Store stderr in an unlinked temp file to prevent pipe buffer deadlocks.
        self._stderr_file = tempfile.TemporaryFile(mode="w+b")
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-profile:v",
            "high",
        ]
        if self.tune:
            cmd.extend(["-tune", self.tune])
        cmd.extend(
            [
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
        )
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )

    def _read_stderr_tail(self, max_bytes: int = 2048) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0, 2)
            size = self._stderr_file.tell()
            self._stderr_file.seek(max(0, size - max_bytes))
            return self._stderr_file.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def write_frame(self, bgr_frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("StreamingVideoEncoder has not been started.")

        if bgr_frame.shape[0] != self.height or bgr_frame.shape[1] != self.width:
            raise ValueError(
                f"Frame shape {bgr_frame.shape[1]}x{bgr_frame.shape[0]} does not match "
                f"encoder dimensions {self.width}x{self.height}."
            )

        if bgr_frame.dtype != np.uint8:
            bgr_frame = np.clip(bgr_frame, 0, 255).astype(np.uint8)
        if not bgr_frame.flags["C_CONTIGUOUS"]:
            bgr_frame = np.ascontiguousarray(bgr_frame)

        try:
            self._proc.stdin.write(bgr_frame.tobytes())
            self._frames_written += 1
        except BrokenPipeError as exc:
            ret = self._proc.poll()
            err_tail = self._read_stderr_tail()
            raise RuntimeError(
                f"FFmpeg encoder pipe closed unexpectedly (exit {ret}): {err_tail}"
            ) from exc

    def finish(self) -> int:
        if self._closed or self._proc is None:
            return self._frames_written

        self._closed = True
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except OSError:
                    pass
            ret = self._proc.wait(timeout=120)
            if ret != 0:
                err_tail = self._read_stderr_tail()
                raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {err_tail}")
        finally:
            if self._stderr_file is not None:
                self._stderr_file.close()
                self._stderr_file = None
            self._proc = None

        return self._frames_written

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._stderr_file is not None:
            self._stderr_file.close()
            self._stderr_file = None
