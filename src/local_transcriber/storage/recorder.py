"""Crash-safe incremental WAV audio and JSONL transcript recorder."""

from __future__ import annotations

import json
import re
import threading
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from local_transcriber.audio.resample import TARGET_SAMPLE_RATE, float32_to_int16_pcm
from local_transcriber.models import ChannelType, SessionInfo, TranscriptSegment


def sanitize_slug(text: str, max_len: int = 40) -> str:
    """Create a filesystem-safe folder slug from an optional meeting title."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", text.strip()).strip("_.-")
    return cleaned[:max_len]


class SessionRecorder:
    """Writes sample-aligned mic.wav, remote.wav, mixed.wav, and crash-safe transcript.jsonl."""

    def __init__(
        self,
        output_root: Path,
        title: str,
        model_name: str,
        compute_type: str,
        device: str,
        language: str,
        device_mic: str,
        device_remote: str,
        save_audio: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._save_audio = save_audio

        now = datetime.now()
        stamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        slug = sanitize_slug(title)
        folder_name = f"{stamp}_{slug}" if slug else stamp

        self.session_dir = Path(output_root) / folder_name
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.session_info = SessionInfo(
            session_id=folder_name,
            title=title.strip() or f"Meeting {now.strftime('%Y-%m-%d %H:%M')}",
            started_at=now.astimezone().isoformat(timespec="seconds"),
            output_dir=self.session_dir,
            model_name=model_name,
            device_mic=device_mic,
            device_remote=device_remote,
            language=language,
            compute_type=compute_type,
            device=device,
        )

        self._jsonl_path = self.session_dir / "transcript.jsonl"
        self._jsonl_file = self._jsonl_path.open("a", encoding="utf-8")

        self._mic_wav: wave.Wave_write | None = None
        self._remote_wav: wave.Wave_write | None = None
        self._mixed_wav: wave.Wave_write | None = None

        self._mic_pending: list[np.ndarray] = []
        self._remote_pending: list[np.ndarray] = []
        self._mic_pending_len = 0
        self._remote_pending_len = 0

        self._mic_samples_total = 0
        self._remote_samples_total = 0
        self._mixed_samples_total = 0

        if self._save_audio:
            self._mic_wav = self._open_wav(self.session_dir / "mic.wav")
            self._remote_wav = self._open_wav(self.session_dir / "remote.wav")
            self._mixed_wav = self._open_wav(self.session_dir / "mixed.wav")

        self._write_session_metadata()

    @staticmethod
    def _open_wav(path: Path) -> wave.Wave_write:
        wf = wave.open(str(path), "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit signed PCM
        wf.setframerate(TARGET_SAMPLE_RATE)
        return wf

    def _write_session_metadata(self) -> None:
        meta_path = self.session_dir / "session.json"
        meta_path.write_text(
            json.dumps(self.session_info.to_dict(), indent=2),
            encoding="utf-8",
        )

    def write_audio(self, channel: ChannelType, samples: np.ndarray) -> None:
        """Append 16 kHz mono float32 samples for one channel and flush aligned mixed frames."""
        if not self._save_audio or samples.size == 0:
            return

        chunk = np.asarray(samples, dtype=np.float32)
        with self._lock:
            if self._closed:
                return

            pcm_bytes = float32_to_int16_pcm(chunk).tobytes()
            if channel == "mic":
                if self._mic_wav is not None:
                    self._mic_wav.writeframes(pcm_bytes)
                self._mic_samples_total += chunk.size
                self._mic_pending.append(chunk)
                self._mic_pending_len += chunk.size
            else:
                if self._remote_wav is not None:
                    self._remote_wav.writeframes(pcm_bytes)
                self._remote_samples_total += chunk.size
                self._remote_pending.append(chunk)
                self._remote_pending_len += chunk.size

            self._flush_mixed_locked()

    def _pop_pending(self, queue: list[np.ndarray], count: int) -> np.ndarray:
        """Pop exact `count` samples from a list of 1D float32 arrays."""
        if count <= 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(count, dtype=np.float32)
        written = 0
        while written < count and queue:
            head = queue[0]
            need = count - written
            if head.size <= need:
                out[written : written + head.size] = head
                written += head.size
                queue.pop(0)
            else:
                out[written:] = head[:need]
                queue[0] = head[need:]
                written += need
        return out

    def _flush_mixed_locked(self) -> None:
        overlap = min(self._mic_pending_len, self._remote_pending_len)
        if overlap <= 0 or self._mixed_wav is None:
            return

        mic_part = self._pop_pending(self._mic_pending, overlap)
        remote_part = self._pop_pending(self._remote_pending, overlap)
        self._mic_pending_len -= overlap
        self._remote_pending_len -= overlap

        mixed = np.clip(mic_part + remote_part, -1.0, 1.0)
        self._mixed_wav.writeframes(float32_to_int16_pcm(mixed).tobytes())
        self._mixed_samples_total += overlap

    def append_segment(self, segment: TranscriptSegment) -> None:
        """Immediately persist a finalized TranscriptSegment to transcript.jsonl."""
        with self._lock:
            if self._closed:
                return
            self._jsonl_file.write(json.dumps(segment.to_dict(), ensure_ascii=False) + "\n")
            self._jsonl_file.flush()

    @property
    def duration_sec(self) -> float:
        max_samples = max(self._mic_samples_total, self._remote_samples_total, self._mixed_samples_total)
        return max_samples / float(TARGET_SAMPLE_RATE)

    def close(self, duration_sec: float | None = None) -> SessionInfo:
        """Pad trailing channel differences, close WAV/JSONL handles, and update session.json."""
        with self._lock:
            if self._closed:
                return self.session_info

            if self._save_audio:
                # Pad the shorter channel with zeros so mic.wav, remote.wav, and mixed.wav match exactly.
                target_total = max(self._mic_samples_total, self._remote_samples_total)
                if self._mic_samples_total < target_total and self._mic_wav is not None:
                    pad_len = target_total - self._mic_samples_total
                    zeros = np.zeros(pad_len, dtype=np.float32)
                    self._mic_wav.writeframes(float32_to_int16_pcm(zeros).tobytes())
                    self._mic_samples_total += pad_len
                    self._mic_pending.append(zeros)
                    self._mic_pending_len += pad_len

                if self._remote_samples_total < target_total and self._remote_wav is not None:
                    pad_len = target_total - self._remote_samples_total
                    zeros = np.zeros(pad_len, dtype=np.float32)
                    self._remote_wav.writeframes(float32_to_int16_pcm(zeros).tobytes())
                    self._remote_samples_total += pad_len
                    self._remote_pending.append(zeros)
                    self._remote_pending_len += pad_len

                self._flush_mixed_locked()

                for wf in (self._mic_wav, self._remote_wav, self._mixed_wav):
                    if wf is not None:
                        try:
                            wf.close()
                        except Exception:
                            pass

            try:
                self._jsonl_file.flush()
                self._jsonl_file.close()
            except Exception:
                pass

            self.session_info.ended_at = datetime.now().astimezone().isoformat(timespec="seconds")
            if duration_sec is not None:
                self.session_info.duration_sec = max(duration_sec, self.duration_sec)
            else:
                self.session_info.duration_sec = self.duration_sec
            self._write_session_metadata()
            self._closed = True
            return self.session_info
