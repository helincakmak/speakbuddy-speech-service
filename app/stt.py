"""
STT Module - Faster Whisper Speech-to-Text
"""

import io
import time
from functools import lru_cache
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from . import config


# ============== Global Model ==============
_whisper_model = None


@dataclass
class TranscriptionResult:
    text: str
    language: str
    confidence: float
    processing_time: float


@lru_cache(maxsize=1)
def load_model():
    """Load and cache Faster Whisper model"""
    global _whisper_model
    
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        
        print(f"[STT] Loading Faster Whisper model: {config.STT_MODEL_SIZE}...")
        start = time.time()
        
        _whisper_model = WhisperModel(
            config.STT_MODEL_SIZE,
            device=config.STT_DEVICE,
            compute_type=config.STT_COMPUTE_TYPE,
            cpu_threads=config.STT_CPU_THREADS,
            num_workers=2
        )
        
        print(f"[STT] Model loaded in {time.time() - start:.2f}s")
    
    return _whisper_model


def _normalize_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Normalize audio for Whisper (mono, 16kHz, float32)"""
    # Mono
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    
    # Float32
    audio = audio.astype(np.float32)
    
    # Normalize amplitude
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    
    # Resample to 16kHz
    if sample_rate != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    
    return audio


def transcribe(audio_data: bytes, language: str = None) -> TranscriptionResult:
    """
    Transcribe audio to text
    
    Args:
        audio_data: Audio file bytes
        language: Language code (None for auto-detect)
    
    Returns: TranscriptionResult
    """
    start_time = time.time()
    
    # Load audio
    buffer = io.BytesIO(audio_data)
    try:
        audio, sample_rate = sf.read(buffer)
    except Exception as e:
        raise ValueError(f"Could not read audio: {e}")
    
    # Check duration
    duration = len(audio) / sample_rate
    if duration > config.STT_MAX_AUDIO_DURATION:
        raise ValueError(f"Audio too long ({duration:.1f}s). Max {config.STT_MAX_AUDIO_DURATION}s.")
    
    # Normalize
    audio = _normalize_audio(audio, sample_rate)
    
    # Transcribe
    model = load_model()
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        best_of=1,
        temperature=0,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200)
    )
    
    # Combine text
    text = " ".join([seg.text.strip() for seg in segments])
    
    return TranscriptionResult(
        text=text,
        language=info.language,
        confidence=info.language_probability,
        processing_time=time.time() - start_time
    )
