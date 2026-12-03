"""AniMotion AI Lite — Local Video-to-Anime Converter for Apple M1 (8GB Unified Memory)."""

from __future__ import annotations

import argparse
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

# Must be set before importing torch so unsupported MPS ops fall back to CPU cleanly.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gradio as gr

from core.anime_converter import AnimeConverter
from core.audio import check_ffmpeg_available, mux_audio_with_video
from core.encoder import StreamingVideoEncoder
from core.temporal import TemporalStabilizer, interpolate_frame_pair
from core.video_loader import (
    VideoStreamLoader,
    compute_target_dimensions,
    probe_video,
)
from utils.config import (
    ALLOWED_RESOLUTIONS,
    DEFAULT_CONFIG,
    FPS_CHOICES,
    MODELS_DIR,
    OUTPUTS_DIR,
    discover_available_styles,
    ensure_directories,
)
from utils.memory import (
    cleanup_memory,
    format_memory_status,
    get_memory_snapshot,
    select_device,
)


@dataclass
class ConversionProgress:
    """Snapshot emitted by the streaming conversion pipeline."""

    percent: float
    status_text: str
    logs_text: str
    memory_text: str
    output_path: Optional[str] = None
    cancelled: bool = False
    error: Optional[str] = None


class SessionController:
    """Holds per-session cancellation event for safe UI stop requests."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.is_running = False

    def start(self) -> threading.Event:
        self.cancel_event.clear()
        self.is_running = True
        return self.cancel_event

    def cancel(self) -> None:
        self.cancel_event.set()

    def finish(self) -> None:
        self.is_running = False


_SESSION_LOCK = threading.Lock()
_SESSIONS: Dict[str, SessionController] = {}


def _get_session_controller(session_id: Optional[str]) -> Tuple[str, SessionController]:
    sid = session_id or uuid.uuid4().hex
    with _SESSION_LOCK:
        controller = _SESSIONS.get(sid)
        if controller is None:
            controller = SessionController()
            _SESSIONS[sid] = controller
    return sid, controller


def _timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _parse_fps_choice(fps_choice: str | float | None, source_fps: float) -> Tuple[float, bool]:
    """Return (target_fps, interpolate_smooth) from user FPS selection."""
    if fps_choice is None:
        return float(source_fps), False
    text = str(fps_choice).strip()
    if not text or text.lower() == "original":
        return float(source_fps), False
    numeric_part = text.split()[0]
    try:
        requested = float(numeric_part)
        if requested <= 0:
            return float(source_fps), False
        interpolate_smooth = requested > (float(source_fps) + 0.5)
        return requested, interpolate_smooth
    except (TypeError, ValueError):
        return float(source_fps), False


def run_conversion_pipeline(
    video_path: str | Path,
    style_key: str = DEFAULT_CONFIG.default_style,
    max_height: int = DEFAULT_CONFIG.default_max_height,
    fps_choice: str = "Original",
    temporal_strength: float = DEFAULT_CONFIG.default_temporal_strength,
    detail_strength: float = DEFAULT_CONFIG.default_detail_strength,
    reference_video_path: Optional[str | Path] = None,
    reference_strength: float = 0.45,
    prefer_mps: bool = True,
    cancel_event: Optional[threading.Event] = None,
    output_dir: Path = OUTPUTS_DIR,
) -> Iterator[ConversionProgress]:
    """Stream-convert an input video to an anime-styled MP4, one frame at a time."""
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_lines: List[str] = []

    def append_log(message: str) -> str:
        log_lines.append(f"[{_timestamp()}] {message}")
        return "\n".join(log_lines[-200:])

    def make_snapshot(
        percent: float,
        status: str,
        output_path: Optional[str] = None,
        cancelled: bool = False,
        error: Optional[str] = None,
    ) -> ConversionProgress:
        mem_str = format_memory_status(get_memory_snapshot())
        return ConversionProgress(
            percent=percent,
            status_text=status,
            logs_text="\n".join(log_lines[-200:]),
            memory_text=mem_str,
            output_path=output_path,
            cancelled=cancelled,
            error=error,
        )

    temp_silent_path: Optional[Path] = None
    converter: Optional[AnimeConverter] = None
    stabilizer: Optional[TemporalStabilizer] = None
    encoder: Optional[StreamingVideoEncoder] = None

    try:
        if not video_path:
            raise ValueError("Please upload an MP4, MOV, or AVI video first.")

        ffmpeg_ok, ffmpeg_msg = check_ffmpeg_available()
        if not ffmpeg_ok:
            raise RuntimeError(ffmpeg_msg)

        append_log(ffmpeg_msg)
        meta = probe_video(video_path)
        target_fps, interpolate_smooth = _parse_fps_choice(fps_choice, meta.fps)
        loader_fps = meta.fps if interpolate_smooth else target_fps
        target_w, target_h = compute_target_dimensions(
            meta.width, meta.height, max_height=int(max_height)
        )

        audio_desc = f"yes ({meta.audio_codec})" if meta.has_audio else "no"
        append_log(
            f"Input: {meta.path.name} | {meta.width}x{meta.height} @ {meta.fps:.2f} FPS | "
            f"Duration: {meta.duration_sec:.2f}s | Codec: {meta.codec} | Audio: {audio_desc}"
        )
        interp_note = " (optical-flow interpolated)" if interpolate_smooth else ""
        append_log(
            f"Output target: {target_w}x{target_h} @ {target_fps:.2f} FPS{interp_note} | "
            f"Style: {style_key} | Temporal: {temporal_strength:.2f} | Detail: {detail_strength:.2f}"
        )
        yield make_snapshot(2.0, "Initializing AnimeGANv2 model...")

        if cancel_event is not None and cancel_event.is_set():
            append_log("Conversion cancelled before model initialization.")
            yield make_snapshot(0.0, "Cancelled", cancelled=True)
            return

        converter = AnimeConverter(
            style_key=style_key,
            models_dir=MODELS_DIR,
            prefer_mps=prefer_mps,
            use_fp16_mps=True,
            detail_strength=float(detail_strength),
            reference_video_path=reference_video_path,
            reference_strength=float(reference_strength),
            log_fn=lambda m: append_log(m),
        )
        stabilizer = TemporalStabilizer(strength=float(temporal_strength))
        yield make_snapshot(5.0, f"Model loaded on {converter.device.type.upper()}. Starting frames...")

        run_id = uuid.uuid4().hex[:8]
        safe_style = style_key.replace("custom:", "").replace(".pt", "")
        timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_silent_path = output_dir / f".tmp_silent_{run_id}.mp4"
        final_output_path = output_dir / f"{meta.path.stem}_{safe_style}_{timestamp_slug}.mp4"

        start_time = time.perf_counter()
        last_ui_update = 0.0
        processed_frames = 0
        encoded_frames = 0
        prev_stylized = None
        prev_time = 0.0
        next_out_time = 0.0

        with VideoStreamLoader(meta.path) as loader:
            for frame_idx, est_total, raw_frame in loader.iter_frames(
                max_height=int(max_height),
                target_fps=loader_fps,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    append_log(f"Cancellation requested at frame {frame_idx}.")
                    break

                if encoder is None:
                    actual_h, actual_w = raw_frame.shape[:2]
                    encoder = StreamingVideoEncoder(
                        output_path=temp_silent_path,
                        width=actual_w,
                        height=actual_h,
                        fps=target_fps,
                        crf=DEFAULT_CONFIG.video_crf,
                        preset=DEFAULT_CONFIG.video_preset,
                        tune=DEFAULT_CONFIG.video_tune,
                    )
                    encoder.start()
                    append_log(
                        f"Streaming encoder opened ({actual_w}x{actual_h} @ {target_fps:.2f} FPS, "
                        f"CRF {DEFAULT_CONFIG.video_crf}, tune={DEFAULT_CONFIG.video_tune})."
                    )

                anime_frame = converter.convert_frame(raw_frame)
                stabilized_frame = stabilizer.stabilize(raw_frame, anime_frame)

                if interpolate_smooth:
                    curr_time = frame_idx / loader_fps
                    if prev_stylized is None:
                        encoder.write_frame(stabilized_frame)
                        encoded_frames += 1
                        next_out_time = encoded_frames / target_fps
                    else:
                        dt_src = max(1e-6, curr_time - prev_time)
                        while next_out_time <= curr_time + 1e-6:
                            frac = (next_out_time - prev_time) / dt_src
                            if frac >= 0.99:
                                encoder.write_frame(stabilized_frame)
                            else:
                                interp = interpolate_frame_pair(
                                    prev_stylized, stabilized_frame, frac
                                )
                                encoder.write_frame(interp)
                                del interp
                            encoded_frames += 1
                            next_out_time = encoded_frames / target_fps
                    prev_stylized = stabilized_frame.copy()
                    prev_time = curr_time
                else:
                    encoder.write_frame(stabilized_frame)
                    encoded_frames += 1

                del raw_frame, anime_frame, stabilized_frame
                processed_frames = frame_idx + 1

                # Periodic memory cleanup to keep 8GB unified RAM flat across long videos
                if processed_frames % DEFAULT_CONFIG.memory_cleanup_interval == 0:
                    cleanup_memory(converter.device, synchronize=False)
                    snap = get_memory_snapshot()
                    if snap.system_percent >= DEFAULT_CONFIG.high_memory_pressure_pct:
                        cleanup_memory(converter.device, synchronize=True)
                        append_log(
                            f"High memory pressure ({snap.system_percent:.0f}%); forced cache flush."
                        )

                now = time.perf_counter()
                if (now - last_ui_update) >= 0.35 or processed_frames == 1:
                    last_ui_update = now
                    elapsed = max(1e-3, now - start_time)
                    fps_proc = processed_frames / elapsed
                    ratio = min(1.0, processed_frames / max(1, est_total))
                    pct = 5.0 + ratio * 90.0
                    eta_sec = max(0.0, (est_total - processed_frames) / max(1e-3, fps_proc))
                    status = (
                        f"{pct:.1f}% | Frame {processed_frames}/{est_total} "
                        f"({encoded_frames} out) | {fps_proc:.2f} fps | ETA {eta_sec:.1f}s"
                    )
                    yield make_snapshot(pct, status)

        prev_stylized = None

        if cancel_event is not None and cancel_event.is_set():
            if encoder is not None:
                encoder.abort()
                encoder = None
            append_log("Conversion cancelled by user. All temporary buffers released.")
            yield make_snapshot(0.0, "Cancelled by user.", cancelled=True)
            return

        if processed_frames == 0 or encoder is None:
            raise RuntimeError("No video frames could be decoded from the input file.")

        encoder.finish()
        encoder = None
        append_log(
            f"Encoded {encoded_frames} output frames ({processed_frames} stylized) to silent H.264 stream."
        )

        # Release neural model and temporal buffers before spawning FFmpeg audio muxer
        if stabilizer is not None:
            stabilizer.reset()
            stabilizer = None
        if converter is not None:
            converter.close()
            converter = None

        yield make_snapshot(96.0, "96.0% | Remuxing original audio into MP4...")
        append_log("Muxing original audio track and writing faststart MP4...")
        mux_audio_with_video(
            silent_video_path=temp_silent_path,
            source_video_path=meta.path,
            output_path=final_output_path,
            audio_bitrate=DEFAULT_CONFIG.audio_bitrate,
        )

        total_elapsed = time.perf_counter() - start_time
        avg_fps = processed_frames / max(1e-3, total_elapsed)
        size_mb = final_output_path.stat().st_size / (1024 * 1024)
        append_log(
            f"Completed in {total_elapsed:.1f}s ({avg_fps:.2f} fps avg). "
            f"Saved: {final_output_path.name} ({size_mb:.2f} MB)."
        )
        yield make_snapshot(
            100.0,
            f"100.0% | Done in {total_elapsed:.1f}s ({processed_frames} frames)",
            output_path=str(final_output_path),
        )

    except Exception as exc:
        err_msg = f"Error: {exc}"
        append_log(err_msg)
        yield make_snapshot(0.0, err_msg, error=str(exc))

    finally:
        if encoder is not None:
            encoder.abort()
        if stabilizer is not None:
            stabilizer.reset()
        if converter is not None:
            converter.close()
        if temp_silent_path is not None and temp_silent_path.exists():
            temp_silent_path.unlink(missing_ok=True)
        cleanup_memory(synchronize=True)


def _style_choices() -> List[Tuple[str, str]]:
    styles: Dict[str, str] = discover_available_styles(MODELS_DIR)
    return [(label, key) for key, label in styles.items()]


def _system_banner() -> str:
    dev, dev_reason = select_device(prefer_mps=True)
    _, ffmpeg_msg = check_ffmpeg_available()
    mem_str = format_memory_status(get_memory_snapshot())
    return (
        f"**Device:** `{dev.type.upper()}` — {dev_reason}  \n"
        f"**FFmpeg:** {ffmpeg_msg}  \n"
        f"**Memory:** {mem_str}"
    )


def _inspect_uploaded_video(video_path: Optional[str]) -> str:
    if not video_path:
        return "Upload an MP4, MOV, or AVI video to inspect stream details."
    try:
        meta = probe_video(video_path)
        audio_info = meta.audio_codec if meta.has_audio else "None"
        return (
            f"File: {meta.path.name} | {meta.width}x{meta.height} | "
            f"{meta.fps:.2f} FPS | {meta.duration_sec:.2f}s | "
            f"Video: {meta.codec} | Audio: {audio_info}"
        )
    except Exception as exc:
        return f"Unsupported or unreadable video: {exc}"


def _gradio_convert(
    video_path: Optional[str],
    style_key: str,
    max_height: int,
    fps_choice: str,
    temporal_strength: float,
    detail_strength: float,
    reference_video_path: Optional[str],
    reference_strength: float,
    prefer_mps: bool,
    session_id: str,
    progress=gr.Progress(track_tqdm=False),
):
    sid, controller = _get_session_controller(session_id)
    cancel_event = controller.start()
    try:
        progress(0.0, desc="Preparing pipeline...")
        for update in run_conversion_pipeline(
            video_path=video_path or "",
            style_key=style_key,
            max_height=int(max_height),
            fps_choice=fps_choice,
            temporal_strength=float(temporal_strength),
            detail_strength=float(detail_strength),
            reference_video_path=reference_video_path or None,
            reference_strength=float(reference_strength),
            prefer_mps=bool(prefer_mps),
            cancel_event=cancel_event,
        ):
            progress(max(0.0, min(1.0, update.percent / 100.0)), desc=update.status_text)
            yield (
                update.output_path,
                update.status_text,
                update.logs_text,
                update.memory_text,
                sid,
            )
    finally:
        controller.finish()


def _gradio_cancel(session_id: str):
    sid, controller = _get_session_controller(session_id)
    controller.cancel()
    return "Cancellation requested — stopping after current frame...", sid


def _refresh_styles_dropdown():
    choices = _style_choices()
    default_val = DEFAULT_CONFIG.default_style
    valid_keys = {k for _, k in choices}
    if default_val not in valid_keys and choices:
        default_val = choices[0][1]
    return gr.Dropdown(choices=choices, value=default_val)


def build_ui() -> gr.Blocks:
    """Construct the Gradio interface for AniMotion AI Lite."""
    ensure_directories()

    with gr.Blocks(title="AniMotion AI Lite — M1 Video-to-Anime") as demo:
        session_state = gr.State(value=lambda: uuid.uuid4().hex)

        gr.Markdown(
            "# AniMotion AI Lite\n"
            "Local **AnimeGANv2** video-to-anime converter optimized for "
            "**Apple MacBook Air M1 (8GB Unified Memory)** — sequential single-frame "
            "processing, motion-compensated temporal smoothing, <=480p capping, and "
            "original audio preservation."
        )

        with gr.Row():
            system_md = gr.Markdown(_system_banner())
            refresh_sys_btn = gr.Button("Refresh System Status", scale=0)

        with gr.Row():
            input_video = gr.Video(
                label="Original Video (MP4 / MOV / AVI)",
                interactive=True,
            )
            output_video = gr.Video(
                label="Converted Anime Video (MP4)",
                interactive=False,
            )

        video_info_box = gr.Textbox(
            label="Source Video Info",
            value="Upload an MP4, MOV, or AVI video to inspect stream details.",
            interactive=False,
        )

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Row():
                    style_dropdown = gr.Dropdown(
                        label="AnimeGANv2 Style",
                        choices=_style_choices(),
                        value=DEFAULT_CONFIG.default_style,
                        scale=4,
                    )
                    refresh_styles_btn = gr.Button("Refresh", scale=1)

                max_height_radio = gr.Radio(
                    label="Max Output Resolution (Hard-capped at 480p)",
                    choices=ALLOWED_RESOLUTIONS,
                    value=DEFAULT_CONFIG.default_max_height,
                )
                fps_dropdown = gr.Dropdown(
                    label="Target FPS (Preserves audio sync)",
                    choices=FPS_CHOICES,
                    value="Original",
                )
                temporal_slider = gr.Slider(
                    label="Temporal Consistency & Flicker Reduction",
                    minimum=0.0,
                    maximum=0.75,
                    step=0.05,
                    value=DEFAULT_CONFIG.default_temporal_strength,
                )
                detail_slider = gr.Slider(
                    label="Detail & Edge Preservation (keeps text & fine lines crisp)",
                    minimum=0.0,
                    maximum=0.65,
                    step=0.05,
                    value=DEFAULT_CONFIG.default_detail_strength,
                )
                with gr.Accordion("Reference Animation Style Match (Optional)", open=False):
                    ref_video = gr.Video(
                        label="Reference Animation Video (e.g., Legend of Hanuman)",
                        interactive=True,
                    )
                    ref_strength_slider = gr.Slider(
                        label="Reference Color & Tone Match Strength",
                        minimum=0.0,
                        maximum=0.85,
                        step=0.05,
                        value=0.45,
                    )
                prefer_mps_chk = gr.Checkbox(
                    label="Use Apple MPS GPU Acceleration (FP16 fast path + CPU fallback)",
                    value=True,
                )

                with gr.Row():
                    convert_btn = gr.Button("Convert to Anime", variant="primary")
                    cancel_btn = gr.Button("Cancel", variant="stop")

            with gr.Column(scale=1):
                progress_box = gr.Textbox(
                    label="Progress & Status",
                    value="Idle",
                    interactive=False,
                )
                memory_box = gr.Textbox(
                    label="Memory Telemetry",
                    value=format_memory_status(get_memory_snapshot()),
                    interactive=False,
                )
                logs_box = gr.Textbox(
                    label="Processing Logs",
                    lines=14,
                    max_lines=20,
                    interactive=False,
                    autoscroll=True,
                )

        input_video.change(
            fn=_inspect_uploaded_video,
            inputs=[input_video],
            outputs=[video_info_box],
        )
        refresh_sys_btn.click(
            fn=_system_banner,
            inputs=[],
            outputs=[system_md],
        )
        refresh_styles_btn.click(
            fn=_refresh_styles_dropdown,
            inputs=[],
            outputs=[style_dropdown],
        )
        convert_btn.click(
            fn=_gradio_convert,
            inputs=[
                input_video,
                style_dropdown,
                max_height_radio,
                fps_dropdown,
                temporal_slider,
                detail_slider,
                ref_video,
                ref_strength_slider,
                prefer_mps_chk,
                session_state,
            ],
            outputs=[
                output_video,
                progress_box,
                logs_box,
                memory_box,
                session_state,
            ],
        )
        cancel_btn.click(
            fn=_gradio_cancel,
            inputs=[session_state],
            outputs=[progress_box, session_state],
        )

    return demo


def _run_cli(args: argparse.Namespace) -> int:
    last_log_count = 0
    for update in run_conversion_pipeline(
        video_path=args.input,
        style_key=args.style,
        max_height=args.max_height,
        fps_choice=args.fps,
        temporal_strength=args.temporal,
        detail_strength=args.detail,
        reference_video_path=args.ref,
        reference_strength=args.ref_strength,
        prefer_mps=not args.cpu,
    ):
        lines = update.logs_text.splitlines() if update.logs_text else []
        if len(lines) > last_log_count:
            for line in lines[last_log_count:]:
                print(line, flush=True)
            last_log_count = len(lines)
        print(f"\r[{update.percent:5.1f}%] {update.status_text} | {update.memory_text}", end="", flush=True)
        if update.error:
            print(f"\nFailed: {update.error}")
            return 1
        if update.output_path:
            print(f"\nOutput written to: {update.output_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="AniMotion AI Lite")
    parser.add_argument("--cli", action="store_true", help="Run conversion in headless CLI mode.")
    parser.add_argument("--input", type=str, help="Input video path (.mp4, .mov, .avi) for --cli.")
    parser.add_argument(
        "--style",
        type=str,
        default=DEFAULT_CONFIG.default_style,
        help=f"Model style key (default: {DEFAULT_CONFIG.default_style}).",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=DEFAULT_CONFIG.default_max_height,
        help="Maximum output height capped at 480 (240, 360, or 480).",
    )
    parser.add_argument(
        "--fps",
        type=str,
        default="Original",
        help="Target FPS ('Original', '60', '48', '30', '24', '15', '12').",
    )
    parser.add_argument(
        "--temporal",
        type=float,
        default=DEFAULT_CONFIG.default_temporal_strength,
        help="Temporal consistency strength (0.0 to 0.75).",
    )
    parser.add_argument(
        "--detail",
        type=float,
        default=DEFAULT_CONFIG.default_detail_strength,
        help="Detail & edge preservation strength (0.0 to 0.65).",
    )
    parser.add_argument(
        "--ref",
        type=str,
        default=None,
        help="Optional reference animation video to match tone/palette from.",
    )
    parser.add_argument(
        "--ref-strength",
        type=float,
        default=0.45,
        help="Reference video color/tone match strength (0.0 to 0.85).",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference instead of MPS.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Gradio server host.")
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port.")
    args = parser.parse_args()

    if args.cli:
        if not args.input:
            parser.error("--input is required when using --cli")
        raise SystemExit(_run_cli(args))

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, inbrowser=False)


if __name__ == "__main__":
    main()
