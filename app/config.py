"""
Configuration - All settings in one place
"""

import os
from pathlib import Path


# ============== TTS (Kokoro ONNX) ==============
TTS_MODEL_PATH = Path(os.getenv("TTS_MODEL_PATH", "/app/models/kokoro-v0_19.onnx"))
TTS_VOICES_PATH = Path(os.getenv("TTS_VOICES_PATH", "/app/models/voices-v1.0.bin"))
TTS_MAX_TEXT_LENGTH = int(os.getenv("TTS_MAX_TEXT_LENGTH", "1000"))

# Kokoro settings
VOICE = "af_heart"
SPEED = 0.95

# FFmpeg audio processing (kids-friendly voice)
FFMPEG_PITCH = 2 ** (2/12)    # +2 semitone (≈1.122)
FFMPEG_TARGET_SPEED = 1.05    # 105% faster
FFMPEG_TREBLE_DB = 6          # +6dB treble
FFMPEG_BASS_DB = -8           # -8dB bass

# ============== STT (Faster Whisper) ==============
STT_MODEL_SIZE = os.getenv("STT_MODEL_SIZE", "base")  # tiny, base, small
STT_DEVICE = "cpu"
STT_COMPUTE_TYPE = "int8"
STT_CPU_THREADS = 4
STT_MAX_AUDIO_DURATION = 60  # seconds

# ============== Server ==============
THREAD_POOL_WORKERS = 4
CORS_ORIGINS = ["*"]
