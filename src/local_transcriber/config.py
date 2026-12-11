"""Application configuration persistence."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


AVAILABLE_MODELS = [
    "large-v3-turbo",
    "large-v3",
    "distil-large-v3",
    "medium",
    "small",
    "base",
    "tiny",
]

AVAILABLE_COMPUTE_TYPES = [
    "float16",
    "int8_float16",
    "int8",
    "float32",
]

AVAILABLE_LANGUAGES = [
    ("auto", "Auto-detect"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("pt", "Portuguese"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("nl", "Dutch"),
]


def get_config_path() -> Path:
    """Return the user configuration file path for Windows, macOS, or Linux."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LocalTranscriber" / "config.json"
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "LocalTranscriber" / "config.json"
    return Path.home() / ".local_transcriber" / "config.json"


def default_output_dir() -> str:
    return str(Path.home() / "Documents" / "LocalTranscriber")


@dataclass(slots=True)
class AppConfig:
    """Persistent user preferences for audio capture, VAD, Whisper model, and storage."""

    model_name: str = "large-v3-turbo"
    compute_type: str = "float16"
    device: str = "cuda"
    language: str = "auto"

    mic_device_name: str = ""
    loopback_device_name: str = ""
    mic_enabled: bool = True
    remote_enabled: bool = True
    mic_label: str = "You"
    remote_label: str = "Remote"

    output_dir: str = ""
    silence_duration_ms: int = 700
    max_segment_sec: float = 15.0
    min_speech_ms: int = 300
    vad_threshold: float = 0.55
    noise_gate_db: float = -45.0
    interim_captions: bool = True
    suppress_speaker_bleed: bool = False
    bleed_ratio_db: float = 12.0
    save_audio: bool = True

    diarize_remote: bool = True
    diarize_threshold: float = 0.55
    diarize_max_speakers: int = 8

    def __post_init__(self) -> None:
        if not self.output_dir:
            self.output_dir = default_output_dir()

    @property
    def whisper_language(self) -> str | None:
        return None if not self.language or self.language == "auto" else self.language

    def save(self, path: Path | None = None) -> Path:
        target = path or get_config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return target

    @classmethod
    def default_for_hardware(
        cls,
        cuda_available: bool,
        mlx_available: bool = False,
    ) -> AppConfig:
        """Return hardware-appropriate first-run defaults (CUDA, Apple Silicon MLX, or CPU)."""
        if mlx_available:
            return cls(
                model_name="large-v3-turbo",
                compute_type="float16",
                device="mlx",
            )
        if cuda_available:
            return cls()
        return cls(
            model_name="small",
            compute_type="int8",
            device="cpu",
        )

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        target = path or get_config_path()
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            valid_fields = {f for f in cls.__dataclass_fields__}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            return cls(**filtered)
        except Exception:
            return cls()
