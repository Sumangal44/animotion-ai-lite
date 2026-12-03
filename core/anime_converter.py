"""Real AnimeGANv2 PyTorch model architecture, weight downloading, and MPS/CPU inference."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.config import DIMENSION_MULTIPLE, MODELS_DIR, PRETRAINED_MODELS
from utils.memory import cleanup_memory, select_device


class ConvNormLReLU(nn.Sequential):
    """Convolution block with padding, single-group instance norm, and LeakyReLU.

    Matches the bryandlee/animegan2-pytorch Generator specification.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | tuple[int, int, int, int] = 1,
        pad_mode: str = "reflect",
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        pad_layer = {
            "zero": nn.ZeroPad2d,
            "same": nn.ReplicationPad2d,
            "reflect": nn.ReflectionPad2d,
        }
        if pad_mode not in pad_layer:
            raise NotImplementedError(f"Unsupported pad_mode: {pad_mode}")
        super().__init__(
            pad_layer[pad_mode](padding),
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=0,
                groups=groups,
                bias=bias,
            ),
            nn.GroupNorm(num_groups=1, num_channels=out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )


class InvertedResBlock(nn.Module):
    """MobileNetV2-style inverted residual bottleneck used in AnimeGANv2."""

    def __init__(self, in_ch: int, out_ch: int, expansion_ratio: int = 2) -> None:
        super().__init__()
        self.use_res_connect = in_ch == out_ch
        bottleneck = int(round(in_ch * expansion_ratio))
        layers: list[nn.Module] = []
        if expansion_ratio != 1:
            layers.append(ConvNormLReLU(in_ch, bottleneck, kernel_size=1, padding=0))
        layers.append(
            ConvNormLReLU(bottleneck, bottleneck, groups=bottleneck, bias=True)
        )
        layers.append(
            nn.Conv2d(bottleneck, out_ch, kernel_size=1, padding=0, bias=False)
        )
        layers.append(nn.GroupNorm(num_groups=1, num_channels=out_ch, affine=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layers(x)
        if self.use_res_connect:
            out = x + out
        return out


class Generator(nn.Module):
    """AnimeGANv2 PyTorch Generator (compatible with bryandlee/animegan2-pytorch weights)."""

    def __init__(self) -> None:
        super().__init__()
        self.block_a = nn.Sequential(
            ConvNormLReLU(3, 32, kernel_size=7, padding=3),
            ConvNormLReLU(32, 64, stride=2, padding=(0, 1, 0, 1)),
            ConvNormLReLU(64, 64),
        )
        self.block_b = nn.Sequential(
            ConvNormLReLU(64, 128, stride=2, padding=(0, 1, 0, 1)),
            ConvNormLReLU(128, 128),
        )
        self.block_c = nn.Sequential(
            ConvNormLReLU(128, 128),
            InvertedResBlock(128, 256, 2),
            InvertedResBlock(256, 256, 2),
            InvertedResBlock(256, 256, 2),
            InvertedResBlock(256, 256, 2),
            ConvNormLReLU(256, 128),
        )
        self.block_d = nn.Sequential(
            ConvNormLReLU(128, 128),
            ConvNormLReLU(128, 128),
        )
        self.block_e = nn.Sequential(
            ConvNormLReLU(128, 64),
            ConvNormLReLU(64, 64),
            ConvNormLReLU(64, 32, kernel_size=7, padding=3),
        )
        self.out_layer = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, align_corners: bool = True) -> torch.Tensor:
        out = self.block_a(x)
        half_size = out.size()[-2:]
        out = self.block_b(out)
        out = self.block_c(out)

        if align_corners:
            out = F.interpolate(out, half_size, mode="bilinear", align_corners=True)
        else:
            out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
        out = self.block_d(out)

        if align_corners:
            out = F.interpolate(out, x.size()[-2:], mode="bilinear", align_corners=True)
        else:
            out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
        out = self.block_e(out)

        out = self.out_layer(out)
        return out


class _V2ConvBlock(nn.Module):
    """Conv2D + GroupNorm(1) + LeakyReLU block matching ptran1203/pytorch-animeGAN."""

    def __init__(
        self,
        channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        padding: int | tuple[int, int, int, int] = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.pad = nn.ReflectionPad2d(padding)
        self.conv = nn.Conv2d(
            channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            padding=0,
            bias=bias,
        )
        self.ins_norm = nn.GroupNorm(num_groups=1, num_channels=out_channels, affine=True)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pad(x)
        out = self.conv(x)
        out = self.ins_norm(out)
        return self.activation(out)


class _V2InvertedResBlock(nn.Module):
    """Inverted residual block matching ptran1203/pytorch-animeGAN."""

    def __init__(
        self,
        channels: int = 256,
        out_channels: int = 256,
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        bottleneck_dim = round(expand_ratio * channels)
        self.conv_block = _V2ConvBlock(
            channels,
            bottleneck_dim,
            kernel_size=1,
            padding=0,
            bias=False,
        )
        self.conv_block2 = _V2ConvBlock(
            bottleneck_dim,
            bottleneck_dim,
            groups=bottleneck_dim,
            bias=True,
        )
        self.conv = nn.Conv2d(
            bottleneck_dim,
            out_channels,
            kernel_size=1,
            padding=0,
            bias=False,
        )
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_channels, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_block(x)
        out = self.conv_block2(out)
        out = self.conv(out)
        out = self.norm(out)
        if out.shape[1] != x.shape[1]:
            return out
        return out + x


class GeneratorV2(nn.Module):
    """AnimeGANv2 PyTorch Generator (compatible with ptran1203/pytorch-animeGAN weights)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv_block1 = nn.Sequential(
            _V2ConvBlock(3, 32, kernel_size=7, stride=1, padding=3),
            _V2ConvBlock(32, 64, kernel_size=3, stride=2, padding=(0, 1, 0, 1)),
            _V2ConvBlock(64, 64, kernel_size=3, stride=1),
        )
        self.conv_block2 = nn.Sequential(
            _V2ConvBlock(64, 128, kernel_size=3, stride=2, padding=(0, 1, 0, 1)),
            _V2ConvBlock(128, 128, kernel_size=3, stride=1),
        )
        self.res_blocks = nn.Sequential(
            _V2ConvBlock(128, 128, kernel_size=3, stride=1),
            _V2InvertedResBlock(128, 256, expand_ratio=2),
            _V2InvertedResBlock(256, 256, expand_ratio=2),
            _V2InvertedResBlock(256, 256, expand_ratio=2),
            _V2InvertedResBlock(256, 256, expand_ratio=2),
            _V2ConvBlock(256, 128, kernel_size=3, stride=1),
        )
        self.conv_block3 = nn.Sequential(
            _V2ConvBlock(128, 128, kernel_size=3, stride=1),
            _V2ConvBlock(128, 128, kernel_size=3, stride=1),
        )
        self.conv_block4 = nn.Sequential(
            _V2ConvBlock(128, 64, kernel_size=3, stride=1),
            _V2ConvBlock(64, 64, kernel_size=3, stride=1),
            _V2ConvBlock(64, 32, kernel_size=7, padding=3, stride=1),
        )
        self.decode_blocks = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_block1(x)
        out = self.conv_block2(out)
        out = self.res_blocks(out)
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
        out = self.conv_block3(out)
        out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
        out = self.conv_block4(out)
        return self.decode_blocks(out)


def download_model_weights(
    style_key: str,
    models_dir: Path = MODELS_DIR,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Path:
    """Resolve local weights or download verified AnimeGANv2 weights into models/."""
    models_dir.mkdir(parents=True, exist_ok=True)

    if style_key.startswith("custom:"):
        custom_name = style_key.split("custom:", 1)[1]
        custom_path = models_dir / custom_name
        if not custom_path.is_file():
            raise FileNotFoundError(f"Custom model file not found: {custom_path}")
        return custom_path

    if style_key not in PRETRAINED_MODELS:
        available = ", ".join(PRETRAINED_MODELS.keys())
        raise ValueError(f"Unknown style '{style_key}'. Available: {available}")

    spec = PRETRAINED_MODELS[style_key]
    target_path = models_dir / spec.filename
    if target_path.is_file() and target_path.stat().st_size > 1_000_000:
        return target_path

    tmp_path = models_dir / f"{spec.filename}.tmp"
    if log_fn:
        log_fn(f"Downloading pretrained AnimeGANv2 weights '{spec.filename}' from GitHub...")

    try:
        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "AniMotion-AI-Lite/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as dst:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                dst.write(chunk)

        if tmp_path.stat().st_size < 1_000_000:
            raise RuntimeError(
                f"Downloaded file for {spec.filename} is unexpectedly small ({tmp_path.stat().st_size} bytes)."
            )
        tmp_path.replace(target_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download '{spec.filename}' from {spec.url}: {exc}. "
            f"You can also download it manually and place it in {models_dir}/."
        ) from exc

    if log_fn:
        size_mb = target_path.stat().st_size / (1024 * 1024)
        log_fn(f"Saved weights to {target_path.name} ({size_mb:.2f} MB).")
    return target_path


def _extract_state_dict(loaded_obj: object) -> dict:
    if isinstance(loaded_obj, dict):
        for candidate_key in ("state_dict", "model_state_dict", "generator", "model"):
            if candidate_key in loaded_obj and isinstance(loaded_obj[candidate_key], dict):
                return loaded_obj[candidate_key]
        return loaded_obj
    raise TypeError(f"Unsupported checkpoint object type: {type(loaded_obj)}")


def apply_detail_preservation(
    raw_bgr: np.ndarray,
    anime_bgr: np.ndarray,
    strength: float = 0.35,
) -> np.ndarray:
    """Transfer crisp high-pass luminance detail from source onto anime output."""
    strength = float(np.clip(strength, 0.0, 0.8))
    if strength <= 0.0:
        return anime_bgr

    raw_lab = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ani_lab = cv2.cvtColor(anime_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    raw_l = raw_lab[:, :, 0]
    raw_blur = cv2.GaussianBlur(raw_l, (0, 0), sigmaX=1.5)
    high_pass = raw_l - raw_blur
    ani_lab[:, :, 0] = np.clip(ani_lab[:, :, 0] + strength * high_pass, 0.0, 255.0)
    result = cv2.cvtColor(ani_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    del raw_lab, ani_lab, raw_l, raw_blur, high_pass
    return result


@dataclass(frozen=True)
class ReferenceStyleProfile:
    """Compact LAB color and tonal statistics extracted from a reference animation video."""

    mean_l: float
    std_l: float
    mean_a: float
    std_a: float
    mean_b: float
    std_b: float
    sampled_frames: int


def extract_reference_style_profile(
    reference_video_path: str | Path,
    num_samples: int = 16,
    log_fn: Optional[Callable[[str], None]] = None,
) -> ReferenceStyleProfile:
    """Stream up to num_samples frames from a reference video to capture its color/tone profile."""
    ref_path = Path(reference_video_path).expanduser().resolve()
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference video not found: {ref_path}")

    cap = cv2.VideoCapture(str(ref_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open reference video: {ref_path}")

    l_vals: list[float] = []
    l_stds: list[float] = []
    a_vals: list[float] = []
    a_stds: list[float] = []
    b_vals: list[float] = []
    b_stds: list[float] = []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 1:
            indices = np.linspace(
                int(total_frames * 0.05),
                max(1, int(total_frames * 0.95)),
                num=max(1, min(num_samples, total_frames)),
                dtype=int,
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                del frame
                lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
                del small
                # Exclude pure letterbox bars (L < 6) so widescreen bars don't skew tone stats
                mask = lab[:, :, 0] > 6.0
                if np.count_nonzero(mask) < 200:
                    mask = np.ones(lab.shape[:2], dtype=bool)
                l_vals.append(float(np.mean(lab[:, :, 0][mask])))
                l_stds.append(float(np.std(lab[:, :, 0][mask])))
                a_vals.append(float(np.mean(lab[:, :, 1][mask])))
                a_stds.append(float(np.std(lab[:, :, 1][mask])))
                b_vals.append(float(np.mean(lab[:, :, 2][mask])))
                b_stds.append(float(np.std(lab[:, :, 2][mask])))
                del lab
        else:
            # Sequential fallback if container lacks frame count
            step = 0
            while len(l_vals) < num_samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if step % 12 == 0:
                    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
                    l_vals.append(float(np.mean(lab[:, :, 0])))
                    l_stds.append(float(np.std(lab[:, :, 0])))
                    a_vals.append(float(np.mean(lab[:, :, 1])))
                    a_stds.append(float(np.std(lab[:, :, 1])))
                    b_vals.append(float(np.mean(lab[:, :, 2])))
                    b_stds.append(float(np.std(lab[:, :, 2])))
                    del small, lab
                del frame
                step += 1
    finally:
        cap.release()

    if not l_vals:
        raise RuntimeError(f"No readable frames found in reference video: {ref_path}")

    profile = ReferenceStyleProfile(
        mean_l=float(np.median(l_vals)),
        std_l=max(8.0, float(np.median(l_stds))),
        mean_a=float(np.median(a_vals)),
        std_a=max(4.0, float(np.median(a_stds))),
        mean_b=float(np.median(b_vals)),
        std_b=max(4.0, float(np.median(b_stds))),
        sampled_frames=len(l_vals),
    )
    if log_fn is not None:
        log_fn(
            f"Reference style profile extracted from '{ref_path.name}' "
            f"({profile.sampled_frames} frames: L={profile.mean_l:.1f}±{profile.std_l:.1f}, "
            f"a={profile.mean_a:.1f}, b={profile.mean_b:.1f})."
        )
    return profile


def apply_reference_style_match(
    anime_bgr: np.ndarray,
    profile: ReferenceStyleProfile,
    strength: float = 0.45,
) -> np.ndarray:
    """Softly align LAB tone and color mood toward an extracted reference animation profile."""
    strength = float(np.clip(strength, 0.0, 0.85))
    if strength <= 0.0:
        return anime_bgr

    lab = cv2.cvtColor(anime_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = lab[:, :, 0] > 6.0
    if np.count_nonzero(mask) < 200:
        mask = np.ones(lab.shape[:2], dtype=bool)

    targets = (
        (profile.mean_l, profile.std_l, 0.70 * strength),
        (profile.mean_a, profile.std_a, strength),
        (profile.mean_b, profile.std_b, strength),
    )
    for ch_idx, (ref_mean, ref_std, ch_blend) in enumerate(targets):
        ch = lab[:, :, ch_idx]
        src_mean = float(np.mean(ch[mask]))
        src_std = max(5.0, float(np.std(ch[mask])))
        scale = float(np.clip(ref_std / src_std, 0.65, 1.45))
        matched = (ch - src_mean) * scale + ref_mean
        lab[:, :, ch_idx] = np.clip((1.0 - ch_blend) * ch + ch_blend * matched, 0.0, 255.0)

    result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    del lab
    return result


def apply_hanuman_3d_grade(
    raw_bgr: np.ndarray,
    anime_bgr: np.ndarray,
) -> np.ndarray:
    """Apply warm mythological 3D CGI chiaroscuro lighting & sculpted contrast."""
    ani_lab = cv2.cvtColor(anime_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    raw_lab = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Blend subtle volumetric shading from source L-channel to retain 3D sculpted depth
    l_norm = np.clip((0.88 * ani_lab[:, :, 0] + 0.12 * raw_lab[:, :, 0]) / 255.0, 0.0, 1.0)
    # Gentle S-curve contrast for rich shadowed backgrounds & warm metallic/skin highlights
    l_curved = l_norm - 0.055 * np.sin(2.0 * np.pi * l_norm)
    ani_lab[:, :, 0] = np.clip(l_curved * 255.0, 0.0, 255.0)

    # Subtle warm amber-gold shift in mid/highlights, preserving deep shadows
    highlight_mask = np.clip((l_norm - 0.25) / 0.75, 0.0, 1.0)
    ani_lab[:, :, 1] = np.clip(ani_lab[:, :, 1] + 2.5 * highlight_mask, 0.0, 255.0)
    ani_lab[:, :, 2] = np.clip(ani_lab[:, :, 2] + 5.5 * highlight_mask, 0.0, 255.0)

    result = cv2.cvtColor(ani_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    del ani_lab, raw_lab, l_norm, l_curved, highlight_mask
    return result


class AnimeConverter:
    """Single-frame AnimeGANv2 inference engine optimized for Apple M1 8GB."""

    def __init__(
        self,
        style_key: str = "paprika",
        models_dir: Path = MODELS_DIR,
        prefer_mps: bool = True,
        use_fp16_mps: bool = True,
        detail_strength: float = 0.35,
        reference_video_path: Optional[str | Path] = None,
        reference_strength: float = 0.45,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.style_key = style_key
        self.models_dir = Path(models_dir)
        self.log_fn = log_fn
        self.use_fp16_mps = bool(use_fp16_mps)
        self.detail_strength = float(np.clip(detail_strength, 0.0, 0.8))
        self.reference_strength = float(np.clip(reference_strength, 0.0, 0.85))
        self.reference_profile: Optional[ReferenceStyleProfile] = None
        if reference_video_path:
            self.reference_profile = extract_reference_style_profile(
                reference_video_path, log_fn=self.log_fn
            )
        spec = PRETRAINED_MODELS.get(style_key)
        self.postprocess_preset = spec.postprocess_preset if spec is not None else None
        self.device, self.device_reason = select_device(prefer_mps=prefer_mps)
        self.dtype = (
            torch.float16
            if (self.device.type == "mps" and self.use_fp16_mps)
            else torch.float32
        )
        self.model: Optional[nn.Module] = None
        self.weights_path: Optional[Path] = None

        self._load_model()

    def _log(self, msg: str) -> None:
        if self.log_fn is not None:
            self.log_fn(msg)

    def _load_model(self) -> None:
        self.weights_path = download_model_weights(
            self.style_key,
            models_dir=self.models_dir,
            log_fn=self.log_fn,
        )
        self._log(
            f"Loading AnimeGANv2 checkpoint '{self.weights_path.name}' "
            f"on {self.device} ({'fp16' if self.dtype == torch.float16 else 'fp32'})..."
        )

        try:
            loaded = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        except Exception:
            loaded = torch.load(self.weights_path, map_location="cpu", weights_only=False)

        if isinstance(loaded, nn.Module):
            model = loaded
        else:
            state_dict = _extract_state_dict(loaded)
            # Strip optional DDP 'module.' prefix if present in custom checkpoints
            cleaned = {
                (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
            }
            if any(k.startswith("conv_block1.") for k in cleaned):
                model = GeneratorV2()
            else:
                model = Generator()
            model.load_state_dict(cleaned, strict=True)

        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        if self.device.type == "cpu":
            # Prevent oneDNN/ACL Conv2d workspace caching from spiking RSS to ~4 GB on 8GB Macs.
            torch.backends.mkldnn.enabled = False
            self.dtype = torch.float32
        elif self.dtype == torch.float16:
            model = model.half()

        self.model = model.to(self.device)
        self._log(f"Model ready: {self.device_reason}")

    def _fallback_to_cpu(self, reason: str) -> None:
        if self.device.type == "cpu":
            return
        self._log(f"Warning: MPS inference error ({reason}). Falling back to CPU.")
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.device_reason = f"CPU fallback active ({reason})"
        torch.backends.mkldnn.enabled = False
        if self.model is not None:
            self.model = self.model.float().to(self.device)
        cleanup_memory("mps", synchronize=False)

    def convert_frame(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Convert a single BGR uint8 frame to anime style (BGR uint8).

        Processes strictly batch_size=1 under torch.inference_mode() and releases
        intermediate tensors immediately.
        """
        if self.model is None:
            raise RuntimeError("AnimeConverter model is not loaded.")
        if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 BGR frame, got shape {bgr_frame.shape}")

        orig_h, orig_w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # Normalize uint8 [0, 255] -> float32 [-1, 1], shape (1, 3, H, W)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().unsqueeze(0).to(torch.float32)
        tensor = tensor.mul_(2.0 / 255.0).sub_(1.0)

        pad_h = (DIMENSION_MULTIPLE - (orig_h % DIMENSION_MULTIPLE)) % DIMENSION_MULTIPLE
        pad_w = (DIMENSION_MULTIPLE - (orig_w % DIMENSION_MULTIPLE)) % DIMENSION_MULTIPLE
        if pad_h > 0 or pad_w > 0:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

        out_tensor: Optional[torch.Tensor] = None
        inp_device: Optional[torch.Tensor] = None

        try:
            with torch.inference_mode():
                inp_device = tensor.to(device=self.device, dtype=self.dtype, non_blocking=False)
                out_tensor = self.model(inp_device)
        except RuntimeError as exc:
            if self.device.type == "mps":
                if inp_device is not None:
                    del inp_device
                    inp_device = None
                if out_tensor is not None:
                    del out_tensor
                    out_tensor = None
                self._fallback_to_cpu(str(exc))
                with torch.inference_mode():
                    inp_device = tensor.to(device=self.device, dtype=self.dtype)
                    out_tensor = self.model(inp_device)
            else:
                raise

        with torch.inference_mode():
            if pad_h > 0 or pad_w > 0:
                out_tensor = out_tensor[:, :, :orig_h, :orig_w]
            out_cpu = (
                out_tensor.squeeze(0)
                .float()
                .clamp(-1.0, 1.0)
                .add(1.0)
                .mul(127.5)
                .round()
                .to(dtype=torch.uint8, device="cpu")
                .permute(1, 2, 0)
                .contiguous()
            )
            out_rgb = out_cpu.numpy()

        del tensor, inp_device, out_tensor, out_cpu
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        del out_rgb

        if self.postprocess_preset == "hanuman_3d":
            out_bgr = apply_hanuman_3d_grade(bgr_frame, out_bgr)

        if self.reference_profile is not None and self.reference_strength > 0.0:
            out_bgr = apply_reference_style_match(
                out_bgr, self.reference_profile, strength=self.reference_strength
            )

        if self.detail_strength > 0.0:
            out_bgr = apply_detail_preservation(
                bgr_frame, out_bgr, strength=self.detail_strength
            )
        return out_bgr

    def close(self) -> None:
        """Release model weights and clear MPS/CPU memory."""
        prev_device = self.device
        if self.model is not None:
            del self.model
            self.model = None
        cleanup_memory(prev_device, synchronize=True)
