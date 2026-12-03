"""Core video processing, AnimeGANv2 inference, temporal consistency, and encoding."""

from core.anime_converter import (
    AnimeConverter,
    Generator,
    GeneratorV2,
    ReferenceStyleProfile,
    download_model_weights,
    extract_reference_style_profile,
)
from core.audio import check_ffmpeg_available, has_audio_stream, mux_audio_with_video
from core.encoder import StreamingVideoEncoder
from core.temporal import TemporalStabilizer
from core.video_loader import (
    VideoMetadata,
    VideoStreamLoader,
    compute_target_dimensions,
    probe_video,
    validate_video_path,
)

__all__ = [
    "AnimeConverter",
    "Generator",
    "GeneratorV2",
    "ReferenceStyleProfile",
    "StreamingVideoEncoder",
    "TemporalStabilizer",
    "VideoMetadata",
    "VideoStreamLoader",
    "check_ffmpeg_available",
    "compute_target_dimensions",
    "download_model_weights",
    "extract_reference_style_profile",
    "has_audio_stream",
    "mux_audio_with_video",
    "probe_video",
    "validate_video_path",
]
