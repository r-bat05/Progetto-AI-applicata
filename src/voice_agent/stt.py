"""Speech-to-text locale con faster-whisper (CPU, int8: 0 VRAM, lascia la GPU a Blender/Ollama).
Installazione: uv sync --extra voice"""
import os
import wave
from pathlib import Path
from typing import Optional

_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel  # import lazy: serve solo con audio
        _model = WhisperModel(os.getenv("WHISPER_MODEL", "small"),
                              device="cpu", compute_type="int8")
    return _model


def transcribe(audio_path: Path, language: Optional[str] = None) -> str:
    """language=None => rilevamento automatico (italiano/inglese)."""
    segments, _info = _get_model().transcribe(
        str(audio_path), language=language, vad_filter=True, beam_size=5)
    return " ".join(s.text.strip() for s in segments).strip()


def record_wav(path: Path, seconds: float = 10.0, samplerate: int = 16000) -> Path:
    """Registra dal microfono (serve `sounddevice`, extra `voice`)."""
    import sounddevice as sd
    data = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(data.tobytes())
    return path
