# AniMotion AI Lite

A local **video-to-anime converter** powered by a real pretrained **AnimeGANv2** PyTorch generator, engineered specifically for **Apple MacBook Air M1 (8GB Unified Memory)**.

## Key Features & M1 8GB Optimizations

- **True Neural AnimeGANv2 Inference:** Uses the official PyTorch `Generator` architecture (`ConvNormLReLU`, `InvertedResBlock`, bilinear upsampling) from [`bryandlee/animegan2-pytorch`](https://github.com/bryandlee/animegan2-pytorch) with real pretrained `.pt` weights.
- **Multiple Anime Styles:** Supports `face_paint_512_v2` (default), `paprika`, `celeba_distill`, `face_paint_512_v1`, plus any compatible custom `.pt` checkpoint placed in `models/`.
- **Zero Full-Video Buffering:** Reads frames sequentially (`1` frame at a time via OpenCV `VideoCapture`) and streams stylized frames directly into an `ffmpeg` raw-video `stdin` pipe (`libx264`).
- **480p Hard Cap & Even Alignment:** Resizes frames to a maximum of `480p` (`240p`, `360p`, or `480p` selectable), preserving aspect ratio and aligning dimensions to multiples of `8` for artifact-free downsampling/upsampling.
- **Motion-Compensated Temporal Consistency:** Reduces inter-frame GAN flicker using backward Farneback optical flow (`cv2.remap`) with occlusion/scene-cut gating, keeping only 2 small frames in RAM (`< 3 MB` at 480p).
- **Apple MPS + Automatic CPU Fallback:** Runs inference on Apple Metal (`mps`) with `PYTORCH_ENABLE_MPS_FALLBACK=1` set before importing `torch`, and automatically falls back to `cpu` if MPS is unavailable or encounters a runtime error.
- **Audio & FPS Preservation:** Probes original FPS and audio streams with `ffprobe`, supports preserving original FPS or downsampling FPS while keeping real-time audio sync, and remuxes the original audio into the final `.mp4`.
- **Memory Monitoring & Cleanup:** Tracks process RSS, unified system RAM, and MPS tensor/driver memory via `psutil` and `torch.mps`, flushing Python GC and MPS caches periodically and on completion/cancellation/error.
- **Gradio Web UI + CLI Mode:** Displays original and converted video previews, progress percentage, ETA, memory telemetry, live processing logs, and a responsive Cancel button.

---

## Project Structure

```text
animotion-ai-lite/
  app.py
  requirements.txt
  models/
  core/
    __init__.py
    video_loader.py
    anime_converter.py
    temporal.py
    audio.py
    encoder.py
  utils/
    __init__.py
    memory.py
    config.py
  outputs/
  uploads/
  README.md
```

---

## 1. FFmpeg Setup (macOS M1)

AniMotion AI Lite uses `ffmpeg` and `ffprobe` for video metadata inspection, streaming H.264 encoding, and audio remuxing.

Install via Homebrew:

```bash
brew install ffmpeg
```

Verify both binaries are available:

```bash
ffmpeg -version
ffprobe -version
```

---

## 2. Installation (macOS Apple Silicon + Python 3.11)

Confirm you are on arm64 Apple Silicon and have Python 3.11 available.

### Option A: Using `uv` (Recommended)

```bash
cd animotion-ai-lite
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Option B: Standard `python3.11` + `pip`

```bash
brew install python@3.11
cd animotion-ai-lite
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify PyTorch MPS detection:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -c "import torch; print('MPS built:', torch.backends.mps.is_built(), 'MPS available:', torch.backends.mps.is_available())"
```

---

## 3. Pretrained Model Weights (Verified Source)

All built-in styles use verified PyTorch AnimeGANv2 weights from **[bryandlee/animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch)** and **[ptran1203/pytorch-animeGAN](https://github.com/ptran1203/pytorch-animeGAN)** (MIT License).

AniMotion AI Lite **automatically downloads** the selected style into `models/` on first use, or you can pre-download them manually:

| Style Key | Description | Verified Source URL |
|---|---|---|
| `legend_of_hanuman` | Stylized 3D mythological CGI (*Arcane* v2 + warm chiaroscuro tone) | `https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_ffhq_Arcane_210624_e350.pt` |
| `arcane_3d` | Painterly 3D CGI style (*Arcane* v2) | `https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_ffhq_Arcane_210624_e350.pt` |
| `paprika` | Satoshi Kon *Paprika* film palette (default) | `https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/paprika.pt` |
| `hayao_v2` | Studio Ghibli (*Hayao*) hand-painted style | `https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_gldv2_Hayao.pt` |
| `shinkai_v2` | Makoto Shinkai luminous sky/scene style | `https://github.com/ptran1203/pytorch-animeGAN/releases/download/v1.2/GeneratorV2_gldv2_Shinkai.pt` |
| `face_paint_512_v2` | Portrait & character anime style | `https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt` |
| `celeba_distill` | Soft webtoon / cel-shaded style | `https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/celeba_distill.pt` |
| `face_paint_512_v1` | Classic high-contrast anime style | `https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v1.pt` |

Manual download commands (optional):

```bash
mkdir -p models
curl -L -o models/face_paint_512_v2.pt https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt
curl -L -o models/paprika.pt https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/paprika.pt
curl -L -o models/celeba_distill.pt https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/celeba_distill.pt
curl -L -o models/face_paint_512_v1.pt https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v1.pt
```

You can also place any compatible AnimeGANv2 `Generator` `.pt` file into `models/` and click **Refresh** in the UI to load it.

---

## 4. Running AniMotion AI Lite

### Gradio Web Interface

```bash
source .venv/bin/activate
python app.py
```

Open `http://127.0.0.1:7860` in Safari or Chrome:
1. Upload an `.mp4`, `.mov`, or `.avi` video in **Original Video**.
2. Choose an **AnimeGANv2 Style**, **Max Output Resolution** (`240`, `360`, or `480`), **Target FPS**, and **Temporal Consistency** strength (`0.35` recommended).
3. Click **Convert to Anime** and monitor live progress, logs, and unified memory telemetry.
4. Preview the exported `.mp4` directly in **Converted Anime Video** (saved in `outputs/`).

### Headless CLI Mode

```bash
python app.py --cli --input path/to/input.mp4 --style face_paint_512_v2 --max-height 480 --fps Original --temporal 0.35
```

Pass `--cpu` to force CPU execution.

---

## 5. Testing Instructions

1. **Generate a short synthetic test clip with audio using FFmpeg** (tests video + audio muxing without needing external assets):

```bash
ffmpeg -y -f lavfi -i testsrc=duration=2:size=640x480:rate=24 \
  -f lavfi -i sine=frequency=440:duration=2 \
  -c:v libx264 -pix_fmt yuv420p -c:a aac uploads/test_clip.mp4
```

2. **Run end-to-end CLI conversion:**

```bash
python app.py --cli --input uploads/test_clip.mp4 --style face_paint_512_v2 --max-height 480
```

3. **Verify output MP4 streams and audio preservation:**

```bash
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,r_frame_rate -of default=noprint_wrappers=1 outputs/test_clip_face_paint_512_v2_*.mp4
```

4. **Test `.mov` and `.avi` inputs** by transcoding the test clip and converting again:

```bash
ffmpeg -y -i uploads/test_clip.mp4 -c:v libx264 -c:a aac uploads/test_clip.mov
ffmpeg -y -i uploads/test_clip.mp4 -c:v mpeg4 -c:a libmp3lame uploads/test_clip.avi
python app.py --cli --input uploads/test_clip.mov --style paprika --max-height 360 --fps 15
python app.py --cli --input uploads/test_clip.avi --style celeba_distill --max-height 480
```

---

## 6. Troubleshooting

- **`FFmpeg/FFprobe not found in PATH`**
  - Run `brew install ffmpeg` and restart your terminal so `/opt/homebrew/bin` is in `PATH`.
- **MPS operator fallback or `NotImplementedError`**
  - `app.py` and `utils/memory.py` automatically set `PYTORCH_ENABLE_MPS_FALLBACK=1` before importing `torch`. If launching Python modules directly, export `PYTORCH_ENABLE_MPS_FALLBACK=1` in your shell or uncheck **Use Apple MPS GPU Acceleration**.
- **High memory pressure on 8GB MacBook Air**
  - Close memory-heavy browser tabs/apps, lower **Max Output Resolution** to `360` or `240`, or reduce **Target FPS** to `15` or `24`. Memory cleanup automatically runs every 15 frames and immediately when unified memory usage reaches 85%.
- **`.avi` original preview does not play in Safari/Chrome**
  - Browsers natively play H.264 `.mp4`/`.mov` in HTML5 `<video>`, not legacy `.avi` codecs. The `.avi` file will still be probed and converted properly, and the **Converted Anime Video** output is always exported as web-playable H.264 + AAC `.mp4`.
- **Model download fails or offline environment**
  - Download the `.pt` files listed in Section 3 manually and place them in `animotion-ai-lite/models/`. The converter checks `models/` locally before attempting any network download.
