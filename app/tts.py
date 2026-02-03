"""
TTS Module - Kokoro ONNX + Optional FFmpeg Processing
Deploy-ready:
- Auto-download model assets if missing (good for Railway / fresh containers)
- Cache ffmpeg availability
- Cache model pipeline
- Safe defaults + validation
"""

from __future__ import annotations

import io
import os
import time
import tempfile
import subprocess
from pathlib import Path
from functools import lru_cache
from typing import Tuple, Optional

import soundfile as sf

from . import config

# ---------------------------
# Model asset URLs (Kokoro ONNX)
# ---------------------------

KOKORO_MODEL_URL = os.getenv(
    "KOKORO_MODEL_URL",
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx",
)

KOKORO_VOICES_URL = os.getenv(
    "KOKORO_VOICES_URL",
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
)

# Optional: voices list json (only for listing UI/debug)
KOKORO_VOICES_JSON_URL = os.getenv(
    "KOKORO_VOICES_JSON_URL",
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.json",
)

# ---------------------------
# Helpers: ensure assets exist
# ---------------------------

def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

def _download(url: str, dst: Path) -> None:
    """
    Simple downloader using stdlib only (works in Railway containers).
    """
    import urllib.request

    _ensure_parent(dst)
    tmp = dst.with_suffix(dst.suffix + ".part")

    print(f"[TTS] Downloading {dst.name} ...")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    print(f"[TTS] Downloaded: {dst} ({dst.stat().st_size} bytes)")

def _file_ok(path: Path, min_bytes: int = 1024 * 1024) -> bool:
    """
    Treat file as ok if it exists and is larger than min_bytes.
    """
    try:
        return path.exists() and path.stat().st_size >= min_bytes
    except:
        return False

def ensure_kokoro_assets() -> None:
    """
    Ensure model + voices files exist.
    If you DON'T commit models to GitHub (recommended), this makes Railway work.
    """
    model_path = Path(str(config.TTS_MODEL_PATH))
    voices_path = Path(str(config.TTS_VOICES_PATH))

    # Model is big; require at least 50MB to consider "ok"
    if not _file_ok(model_path, min_bytes=50 * 1024 * 1024):
        _download(KOKORO_MODEL_URL, model_path)

    # Voices bin is smaller; require at least 1MB
    if not _file_ok(voices_path, min_bytes=1 * 1024 * 1024):
        _download(KOKORO_VOICES_URL, voices_path)

    # Optional voices.json (only for listing)
    # Download only if not present and if you want it:
    want_json = os.getenv("KOKORO_DOWNLOAD_VOICES_JSON", "0") == "1"
    if want_json:
        voices_json = voices_path.parent / "voices.json"
        if not _file_ok(voices_json, min_bytes=1 * 1024 * 1024):
            _download(KOKORO_VOICES_JSON_URL, voices_json)


# ---------------------------
# Voices list (API validation)
# ---------------------------

def get_voices() -> list[str]:
    """
    Minimal safe list. You can expand later.
    Keep short to avoid invalid-voice errors.
    """
    return [
        "af_heart",
        "af_bella",
    ]


# ---------------------------
# FFmpeg (cached availability)
# ---------------------------

@lru_cache(maxsize=1)
def ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False


def _process_with_ffmpeg(input_buffer: io.BytesIO) -> io.BytesIO:
    """
    Apply FFmpeg processing:
    - Pitch / tempo via rubberband
    - Treble / bass EQ
    Falls back to original if processing fails.
    """
    # Create temp files
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
        tmp_in.write(input_buffer.getvalue())
        tmp_in_path = tmp_in.name

    tmp_out_path = tmp_in_path.replace(".wav", "_out.wav")

    try:
        filters = [
            f"rubberband=pitch={config.FFMPEG_PITCH}:tempo={config.FFMPEG_TARGET_SPEED}",
            f"treble=gain={config.FFMPEG_TREBLE_DB}:frequency=3000",
            f"bass=gain={config.FFMPEG_BASS_DB}:frequency=100",
        ]

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", tmp_in_path,
            "-af", ",".join(filters),
            "-codec:a", "pcm_s16le",
            tmp_out_path,
        ]

        subprocess.run(cmd, capture_output=True, check=True)

        with open(tmp_out_path, "rb") as f:
            output = io.BytesIO(f.read())
        output.seek(0)
        return output

    except subprocess.CalledProcessError as e:
        err = (e.stderr.decode(errors="ignore") if e.stderr else str(e))
        print(f"[TTS] FFmpeg processing failed, fallback to raw wav. Error: {err}")
        input_buffer.seek(0)
        return input_buffer

    finally:
        for f in (tmp_in_path, tmp_out_path):
            try:
                if os.path.exists(f):
                    os.unlink(f)
            except:
                pass


# ---------------------------
# Model (cached)
# ---------------------------

_kokoro_pipeline = None

@lru_cache(maxsize=1)
def load_model():
    """
    Load and cache Kokoro ONNX model (singleton).
    """
    global _kokoro_pipeline

    if _kokoro_pipeline is None:
        ensure_kokoro_assets()

        from kokoro_onnx import Kokoro

        print("[TTS] Loading Kokoro model...")
        start = time.time()

        _kokoro_pipeline = Kokoro(
            str(config.TTS_MODEL_PATH),
            str(config.TTS_VOICES_PATH),
        )

        print(f"[TTS] Model loaded in {time.time() - start:.2f}s")

    return _kokoro_pipeline


# ---------------------------
# Public API
# ---------------------------

def synthesize(
    text: str,
    voice: Optional[str] = None,
    speed: Optional[float] = None,
) -> Tuple[io.BytesIO, float, float]:
    """
    Synthesize speech from text.

    Returns:
      (audio_buffer_wav, processing_time_seconds, audio_duration_seconds)
    """
    start_time = time.time()

    voice = voice or config.VOICE
    speed = speed or config.SPEED

    # Validate text
    if not text or not text.strip():
        raise ValueError("Text is empty.")
    if len(text) > config.TTS_MAX_TEXT_LENGTH:
        raise ValueError(f"Text too long. Max {config.TTS_MAX_TEXT_LENGTH} chars.")

    # Validate voice
    allowed = set(get_voices())
    if voice not in allowed:
        raise ValueError(f"Invalid voice '{voice}'. Allowed: {sorted(allowed)}")

    pipeline = load_model()

    # Kokoro synthesis
    samples, sample_rate = pipeline.create(text=text, voice=voice, speed=speed)
    audio_duration = float(len(samples)) / float(sample_rate)

    # Write raw wav
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    buffer.seek(0)

    # Optional FFmpeg post-processing
    if ffmpeg_available():
        buffer = _process_with_ffmpeg(buffer)
        # tempo increases => output duration reduces
        try:
            audio_duration = audio_duration / float(config.FFMPEG_TARGET_SPEED)
        except:
            pass
    else:
        # Railway image might not have ffmpeg; okay.
        print("[TTS] FFmpeg not available, skipping audio processing")

    processing_time = time.time() - start_time
    return buffer, processing_time, audio_duration
