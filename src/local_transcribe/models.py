"""Core data models for audio devices, utterances, transcript segments, and sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np


ChannelType = Literal["mic", "remote"]


@dataclass(frozen=True, slots=True)
class AudioDevice:
    """Represents a Windows WASAPI microphone or loopback output audio device."""

    index: int
    name: str
    is_loopback: bool
    is_default: bool
    sample_rate: int
    channels: int
    host_api: str = "Windows WASAPI"

    @property
    def display_name(self) -> str:
        prefix = "[Default] " if self.is_default else ""
        return f"{prefix}{self.name}"


@dataclass(slots=True)
class Utterance:
    """A segmented speech chunk ready for Whisper inference."""

    channel: ChannelType
    speaker: str
    start_sec: float
    end_sec: float
    audio: np.ndarray
    is_interim: bool = False
    utterance_id: str = ""


@dataclass(slots=True)
class TranscriptSegment:
    """A transcribed utterance belonging to a meeting session."""

    id: str
    channel: ChannelType
    speaker: str
    start_sec: float
    end_sec: float
    text: str
    speaker_id: str = ""
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def __post_init__(self) -> None:
        if not self.speaker_id:
            self.speaker_id = self.channel

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "channel": self.channel,
            "speaker": self.speaker,
            "speaker_id": self.speaker_id or self.channel,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "text": self.text,
            "avg_logprob": round(self.avg_logprob, 4),
            "no_speech_prob": round(self.no_speech_prob, 4),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        channel = data["channel"]
        return cls(
            id=str(data["id"]),
            channel=channel,
            speaker=str(data["speaker"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            text=str(data["text"]),
            speaker_id=str(data.get("speaker_id") or channel),
            avg_logprob=float(data.get("avg_logprob", 0.0)),
            no_speech_prob=float(data.get("no_speech_prob", 0.0)),
            created_at=str(data.get("created_at", "")),
        )


@dataclass(slots=True)
class SessionInfo:
    """Metadata describing a recorded meeting transcription session."""

    session_id: str
    title: str
    started_at: str
    output_dir: Path
    model_name: str
    device_mic: str
    device_remote: str
    language: str = "auto"
    compute_type: str = "float16"
    device: str = "cuda"
    ended_at: str = ""
    duration_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_sec": round(self.duration_sec, 3),
            "output_dir": str(self.output_dir),
            "model_name": self.model_name,
            "compute_type": self.compute_type,
            "device": self.device,
            "language": self.language,
            "device_mic": self.device_mic,
            "device_remote": self.device_remote,
        }
