"""Speech to text with Faster-Whisper. Audio never leaves the machine."""

import io

from faster_whisper import WhisperModel


def load_model(name: str) -> WhisperModel:
    """Load a Whisper model on the CPU. The first use downloads it (about 150 MB for base.en)."""
    return WhisperModel(name, device="cpu", compute_type="int8")


def transcribe(model: WhisperModel, audio: bytes) -> str:
    segments, _ = model.transcribe(io.BytesIO(audio), vad_filter=True)
    return " ".join(s.text.strip() for s in segments)
