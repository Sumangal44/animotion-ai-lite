"""Lightweight motion-compensated temporal consistency and flicker reduction."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class TemporalStabilizer:
    """Reduces inter-frame GAN flicker using backward optical flow and occlusion gating.

    Optimized for 8GB unified memory: keeps only the previous grayscale raw frame and
    previous stylized BGR frame at output resolution (< 3 MB total at 480p).
    """

    def __init__(
        self,
        strength: float = 0.35,
        scene_cut_threshold: float = 28.0,
        flow_max_side: int = 240,
    ) -> None:
        self.strength = float(np.clip(strength, 0.0, 0.80))
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.flow_max_side = int(max(96, flow_max_side))

        self._prev_raw_gray: Optional[np.ndarray] = None
        self._prev_stylized: Optional[np.ndarray] = None
        self._grid_x: Optional[np.ndarray] = None
        self._grid_y: Optional[np.ndarray] = None
        self._grid_shape: Optional[tuple[int, int]] = None

    def reset(self) -> None:
        """Clear stored reference frames."""
        self._prev_raw_gray = None
        self._prev_stylized = None
        self._grid_x = None
        self._grid_y = None
        self._grid_shape = None

    def _ensure_grid(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid_shape != (height, width) or self._grid_x is None or self._grid_y is None:
            xs = np.arange(width, dtype=np.float32)
            ys = np.arange(height, dtype=np.float32)
            self._grid_x, self._grid_y = np.meshgrid(xs, ys)
            self._grid_shape = (height, width)
        return self._grid_x, self._grid_y

    def stabilize(self, raw_bgr: np.ndarray, stylized_bgr: np.ndarray) -> np.ndarray:
        """Apply temporal stabilization between consecutive frames.

        Args:
            raw_bgr: Original input frame (BGR uint8) at target resolution.
            stylized_bgr: Current AnimeGANv2 output frame (BGR uint8).
        """
        if self.strength <= 0.0:
            return stylized_bgr

        height, width = stylized_bgr.shape[:2]
        curr_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)

        if (
            self._prev_raw_gray is None
            or self._prev_stylized is None
            or self._prev_raw_gray.shape != curr_gray.shape
            or self._prev_stylized.shape != stylized_bgr.shape
        ):
            self._prev_raw_gray = curr_gray
            self._prev_stylized = stylized_bgr.copy()
            return stylized_bgr

        # Compute backward optical flow from current frame to previous frame at reduced resolution
        scale = min(1.0, self.flow_max_side / float(max(height, width)))
        flow_w = max(32, int(round(width * scale)))
        flow_h = max(32, int(round(height * scale)))

        if scale < 1.0:
            curr_small = cv2.resize(curr_gray, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
            prev_small = cv2.resize(
                self._prev_raw_gray, (flow_w, flow_h), interpolation=cv2.INTER_AREA
            )
        else:
            curr_small = curr_gray
            prev_small = self._prev_raw_gray

        flow_small = cv2.calcOpticalFlowFarneback(
            curr_small,
            prev_small,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

        if flow_w != width or flow_h != height:
            flow = cv2.resize(flow_small, (width, height), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= float(width) / float(flow_w)
            flow[..., 1] *= float(height) / float(flow_h)
        else:
            flow = flow_small

        grid_x, grid_y = self._ensure_grid(height, width)
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]

        warped_prev_gray = cv2.remap(
            self._prev_raw_gray,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        abs_diff = cv2.absdiff(curr_gray, warped_prev_gray).astype(np.float32)
        mean_diff = float(np.mean(abs_diff))

        # Scene cut / sudden flash: skip blending to prevent ghosting
        if mean_diff > self.scene_cut_threshold:
            self._prev_raw_gray = curr_gray
            self._prev_stylized = stylized_bgr.copy()
            return stylized_bgr

        warped_prev_stylized = cv2.remap(
            self._prev_stylized,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Motion & occlusion-aware confidence mask: high in stable areas, low on disocclusions
        confidence = np.exp(-((abs_diff / 18.0) ** 2))
        confidence = cv2.GaussianBlur(confidence, (9, 9), 0)
        alpha = (self.strength * confidence)[..., None]

        curr_f32 = stylized_bgr.astype(np.float32)
        prev_f32 = warped_prev_stylized.astype(np.float32)
        blended = (1.0 - alpha) * curr_f32 + alpha * prev_f32
        result = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)

        self._prev_raw_gray = curr_gray
        self._prev_stylized = result.copy()

        del flow_small, flow, map_x, map_y, warped_prev_gray, abs_diff
        del warped_prev_stylized, confidence, alpha, curr_f32, prev_f32, blended
        return result


def interpolate_frame_pair(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    t: float,
    flow_max_side: int = 240,
    scene_cut_threshold: float = 28.0,
) -> np.ndarray:
    """Synthesize an intermediate frame at fraction t in (0, 1) using optical flow."""
    t = float(np.clip(t, 0.0, 1.0))
    if t <= 0.01:
        return frame_a
    if t >= 0.99:
        return frame_b

    height, width = frame_a.shape[:2]
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)

    # Skip interpolation across hard scene cuts to prevent ghosting
    if float(np.mean(cv2.absdiff(gray_a, gray_b))) > scene_cut_threshold:
        return frame_a if t < 0.5 else frame_b

    scale = min(1.0, flow_max_side / float(max(height, width)))
    flow_w = max(32, int(round(width * scale)))
    flow_h = max(32, int(round(height * scale)))

    if scale < 1.0:
        small_a = cv2.resize(gray_a, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
        small_b = cv2.resize(gray_b, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
    else:
        small_a = gray_a
        small_b = gray_b

    flow_ab = cv2.calcOpticalFlowFarneback(
        small_a, small_b, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    flow_ba = cv2.calcOpticalFlowFarneback(
        small_b, small_a, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )

    if flow_w != width or flow_h != height:
        flow_ab = cv2.resize(flow_ab, (width, height), interpolation=cv2.INTER_LINEAR)
        flow_ab[..., 0] *= float(width) / float(flow_w)
        flow_ab[..., 1] *= float(height) / float(flow_h)
        flow_ba = cv2.resize(flow_ba, (width, height), interpolation=cv2.INTER_LINEAR)
        flow_ba[..., 0] *= float(width) / float(flow_w)
        flow_ba[..., 1] *= float(height) / float(flow_h)

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    # Approximate bidirectional motion at t using scaled flows
    warp_a = cv2.remap(
        frame_a,
        grid_x - t * flow_ab[..., 0],
        grid_y - t * flow_ab[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warp_b = cv2.remap(
        frame_b,
        grid_x - (1.0 - t) * flow_ba[..., 0],
        grid_y - (1.0 - t) * flow_ba[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    blended = (1.0 - t) * warp_a.astype(np.float32) + t * warp_b.astype(np.float32)
    result = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
    del gray_a, gray_b, small_a, small_b, flow_ab, flow_ba, grid_x, grid_y, warp_a, warp_b, blended
    return result
