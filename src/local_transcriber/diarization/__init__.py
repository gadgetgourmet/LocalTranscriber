"""Local ONNX speaker embedding and diarization for multi-party Zoom calls."""

from local_transcriber.diarization.diarizer import (
    OnlineSpeakerDiarizer,
    SpeakerEmbedder,
    diarize_offline_segments,
    ensure_speaker_model,
)

__all__ = [
    "OnlineSpeakerDiarizer",
    "SpeakerEmbedder",
    "diarize_offline_segments",
    "ensure_speaker_model",
]
