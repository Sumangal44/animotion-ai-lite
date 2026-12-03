"""Application configuration, paths, and AnimeGANv2 model registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
UPLOADS_DIR: Path = BASE_DIR / "uploads"

SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi")
ALLOWED_RESOLUTIONS: List[int] = [240, 360, 480]
MAX_OUTPUT_HEIGHT: int = 480
MAX_OUTPUT_WIDTH: int = 854
DIMENSION_MULTIPLE: int = 8

FPS_CHOICES: List[str] = [
    "Original",
    "60 (Smooth)",
    "48 (Smooth)",
    "30",
    "24",
    "15",
    "12",
]


@dataclass(frozen=True)
class PretrainedModelSpec:
    """Metadata and verified source for a pretrained AnimeGANv2 model."""

    key: str
    display_name: str
    filename: str
    url: str
    description: str
    postprocess_preset: Optional[str] = None


# Verified pretrained weights from bryandlee/animegan2-pytorch & ptran1203/pytorch-animeGAN (MIT)
PRETRAINED_MODELS: Dict[str, PretrainedModelSpec] = {
    "legend_of_hanuman": PretrainedModelSpec(
        key="legend_of_hanuman",
        display_name="Legend of Hanuman (Stylized 3D Mythological CGI)",
        filename="GeneratorV2_ffhq_Arcane_210624_e350.pt",
        url="https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_ffhq_Arcane_210624_e350.pt",
        description="Sculpted 3D CGI look (Arcane AnimeGANv2 + warm chiaroscuro bronze/gold tone & detail).",
        postprocess_preset="hanuman_3d",
    ),
    "arcane_3d": PretrainedModelSpec(
        key="arcane_3d",
        display_name="Arcane 3D (Painterly 3D CGI)",
        filename="GeneratorV2_ffhq_Arcane_210624_e350.pt",
        url="https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_ffhq_Arcane_210624_e350.pt",
        description="Stylized 3D painted CGI look from ptran1203/pytorch-animeGAN.",
    ),
    "paprika": PretrainedModelSpec(
        key="paprika",
        display_name="Paprika (Cinematic & Scenes)",
        filename="paprika.pt",
        url="https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/paprika.pt",
        description="Vibrant cel-shaded film style; best for landscapes, action, and full-frame scenes.",
    ),
    "hayao_v2": PretrainedModelSpec(
        key="hayao_v2",
        display_name="Hayao v2 (Studio Ghibli Style)",
        filename="GeneratorV2_gldv2_Hayao.pt",
        url="https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_gldv2_Hayao.pt",
        description="Warm hand-painted anime backgrounds inspired by Studio Ghibli.",
    ),
    "shinkai_v2": PretrainedModelSpec(
        key="shinkai_v2",
        display_name="Shinkai v2 (Makoto Shinkai Luminous Style)",
        filename="GeneratorV2_gldv2_Shinkai.pt",
        url="https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_gldv2_Shinkai.pt",
        description="Rich skies and crisp luminous anime lighting inspired by Makoto Shinkai.",
    ),
    "face_paint_512_v2": PretrainedModelSpec(
        key="face_paint_512_v2",
        display_name="Face Paint v2 (Portraits & Characters)",
        filename="face_paint_512_v2.pt",
        url="https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt",
        description="Clean anime style best suited for character close-ups and portraits.",
    ),
    "celeba_distill": PretrainedModelSpec(
        key="celeba_distill",
        display_name="CelebA Distill (Webtoon Style)",
        filename="celeba_distill.pt",
        url="https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/celeba_distill.pt",
        description="Soft webtoon / cel-shaded style distilled from CelebA-HQ.",
    ),
    "face_paint_512_v1": PretrainedModelSpec(
        key="face_paint_512_v1",
        display_name="Face Paint v1 (Classic)",
        filename="face_paint_512_v1.pt",
        url="https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v1.pt",
        description="Earlier 512px anime portrait style with sharper line contrast.",
    ),
}


@dataclass(frozen=True)
class AppConfig:
    """Runtime defaults tuned for Apple MacBook Air M1 (8GB unified memory)."""

    default_style: str = "paprika"
    default_max_height: int = 480
    default_temporal_strength: float = 0.35
    default_detail_strength: float = 0.35
    memory_cleanup_interval: int = 15
    high_memory_pressure_pct: float = 85.0
    video_crf: int = 17
    video_preset: str = "fast"
    video_tune: str = "animation"
    audio_bitrate: str = "192k"


DEFAULT_CONFIG = AppConfig()


def ensure_directories() -> None:
    """Create required workspace directories if they do not exist."""
    for directory in (MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def discover_available_styles(models_dir: Path = MODELS_DIR) -> Dict[str, str]:
    """Return mapping of style_key -> UI label for built-in and custom .pt models."""
    styles: Dict[str, str] = {}
    known_filenames = {spec.filename for spec in PRETRAINED_MODELS.values()}

    for key, spec in PRETRAINED_MODELS.items():
        local_path = models_dir / spec.filename
        status = "local" if local_path.is_file() else "auto-download"
        styles[key] = f"{spec.display_name} [{status}]"

    if models_dir.is_dir():
        for pt_file in sorted(models_dir.glob("*.pt")):
            if pt_file.name not in known_filenames:
                custom_key = f"custom:{pt_file.name}"
                styles[custom_key] = f"Custom ({pt_file.stem}) [local]"

    return styles
