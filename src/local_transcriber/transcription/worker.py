"""Dedicated Qt worker thread owning WhisperModel with prioritized final/interim queues."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from local_transcriber.diarization.diarizer import (
    OnlineSpeakerDiarizer,
    SpeakerEmbedder,
    diarize_offline_segments,
)
from local_transcriber.models import TranscriptSegment, Utterance
from local_transcriber.storage.exporter import sort_segments
from local_transcriber.transcription.engine import WhisperEngine

logger = logging.getLogger(__name__)


class TranscriptionWorker(QObject):
    """Runs all Whisper GPU inference on one dedicated QThread."""

    model_loading = Signal(str)
    model_ready = Signal(dict)
    model_error = Signal(str)
    diarizer_status = Signal(str)

    segment_ready = Signal(object)      # TranscriptSegment
    interim_ready = Signal(object)      # TranscriptSegment
    inference_stats = Signal(float, int)  # last_latency_sec, pending_final_count

    retranscribe_progress = Signal(str, int)
    retranscribe_done = Signal(list)
    retranscribe_error = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._engine = WhisperEngine()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._diarizer_lock = threading.Lock()

        self._running = False
        self._language: str | None = None

        self._diarize_enabled = True
        self._diarize_remote_label = "Remote"
        self._diarize_threshold = 0.55
        self._diarize_max_speakers = 8
        self._embedder: SpeakerEmbedder | None = None
        self._embedder_failed = False
        self._diarizer: OnlineSpeakerDiarizer | None = None

        self._final_queue: deque[Utterance] = deque()
        self._latest_interim: dict[str, Utterance] = {}  # at most 1 pending interim per channel
        self._pending_load: tuple[str, str, str] | None = None
        self._pending_retranscribe: dict | None = None

    @Slot()
    def start_loop(self) -> None:
        """Entry point when the QThread starts."""
        with self._lock:
            self._running = True

        while True:
            task_kind, payload = self._next_task()
            if task_kind == "stop":
                break
            if task_kind == "load":
                model_name, device, compute_type = payload
                self._handle_load(model_name, device, compute_type)
            elif task_kind == "retranscribe":
                self._handle_retranscribe(payload)
            elif task_kind == "utterance":
                self._handle_utterance(payload)

    def _next_task(self) -> tuple[str, object]:
        with self._cond:
            while self._running:
                if self._pending_load is not None:
                    load_req = self._pending_load
                    self._pending_load = None
                    return ("load", load_req)

                if self._final_queue:
                    return ("utterance", self._final_queue.popleft())

                if self._pending_retranscribe is not None:
                    req = self._pending_retranscribe
                    self._pending_retranscribe = None
                    return ("retranscribe", req)

                if self._latest_interim:
                    # Pop the earliest available interim channel.
                    key = next(iter(self._latest_interim))
                    utt = self._latest_interim.pop(key)
                    return ("utterance", utt)

                self._cond.wait(timeout=0.25)

            # Drain remaining final utterances on shutdown before exiting.
            if self._final_queue:
                return ("utterance", self._final_queue.popleft())
            return ("stop", None)

    def request_load_model(self, model_name: str, device: str, compute_type: str) -> None:
        with self._cond:
            self._pending_load = (model_name, device, compute_type)
            self._cond.notify_all()

    def set_language(self, language: str | None) -> None:
        with self._lock:
            self._language = language

    def configure_diarization(
        self,
        enabled: bool,
        remote_label: str,
        threshold: float,
        max_speakers: int,
    ) -> None:
        with self._diarizer_lock:
            self._diarize_enabled = bool(enabled)
            self._diarize_remote_label = remote_label.strip() or "Remote"
            self._diarize_threshold = float(threshold)
            self._diarize_max_speakers = max(1, int(max_speakers))
            if self._diarizer is not None:
                self._diarizer.base_label = self._diarize_remote_label
                self._diarizer.similarity_threshold = self._diarize_threshold
                self._diarizer.max_speakers = self._diarize_max_speakers

    def reset_diarizer(self) -> None:
        with self._diarizer_lock:
            if self._diarizer is not None:
                self._diarizer.reset(
                    base_label=self._diarize_remote_label,
                    similarity_threshold=self._diarize_threshold,
                    max_speakers=self._diarize_max_speakers,
                )

    def rename_speaker(self, speaker_id: str, new_name: str) -> None:
        with self._diarizer_lock:
            if self._diarizer is not None:
                self._diarizer.rename_speaker(speaker_id, new_name)

    def _ensure_diarizer(self) -> tuple[SpeakerEmbedder | None, OnlineSpeakerDiarizer | None]:
        with self._diarizer_lock:
            if not self._diarize_enabled:
                return None, None
            if self._embedder is not None and self._diarizer is not None:
                return self._embedder, self._diarizer
            if self._embedder_failed:
                return None, None

        # Load/download outside lock; emit status so UI stays informed.
        try:
            self.diarizer_status.emit("Loading local speaker diarization model...")
            embedder = SpeakerEmbedder()
            with self._diarizer_lock:
                self._embedder = embedder
                if self._diarizer is None:
                    self._diarizer = OnlineSpeakerDiarizer(
                        embedder,
                        base_label=self._diarize_remote_label,
                        similarity_threshold=self._diarize_threshold,
                        max_speakers=self._diarize_max_speakers,
                    )
                self.diarizer_status.emit("Speaker diarization ready.")
                return self._embedder, self._diarizer
        except Exception as exc:
            logger.warning("Speaker diarization unavailable, falling back to single Remote label: %s", exc)
            with self._diarizer_lock:
                self._embedder_failed = True
            self.diarizer_status.emit(f"Diarization disabled (using single Remote label): {exc}")
            return None, None

    def enqueue_utterance(self, utterance: Utterance) -> None:
        with self._cond:
            if utterance.is_interim:
                # Replace any older unconsumed interim for this channel so lag never accumulates.
                self._latest_interim[utterance.channel] = utterance
            else:
                # Clear stale interim for this channel since final utterance replaces it.
                self._latest_interim.pop(utterance.channel, None)
                self._final_queue.append(utterance)
            self._cond.notify_all()

    def request_retranscribe(
        self,
        *,
        mic_wav: Path | None,
        remote_wav: Path | None,
        mic_label: str,
        remote_label: str,
        language: str | None,
        custom_names: dict[str, str] | None = None,
    ) -> None:
        with self._cond:
            self._pending_retranscribe = {
                "mic_wav": mic_wav,
                "remote_wav": remote_wav,
                "mic_label": mic_label,
                "remote_label": remote_label,
                "language": language,
                "custom_names": dict(custom_names or {}),
            }
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._latest_interim.clear()
            self._cond.notify_all()

    def _handle_load(self, model_name: str, device: str, compute_type: str) -> None:
        self.model_loading.emit(model_name)
        try:
            info = self._engine.load(model_name, device=device, compute_type=compute_type)
            self.model_ready.emit(info)
            if self._diarize_enabled:
                self._ensure_diarizer()
        except Exception as exc:
            logger.exception("Failed to load Whisper model %s", model_name)
            self.model_error.emit(str(exc))

    def _handle_utterance(self, utterance: Utterance) -> None:
        if not self._engine.is_loaded:
            return
        with self._lock:
            lang = self._language

        t0 = time.perf_counter()
        try:
            seg = self._engine.transcribe_utterance(utterance, language=lang)
        except Exception as exc:
            logger.exception("Whisper utterance inference failed: %s", exc)
            return
        elapsed = time.perf_counter() - t0

        with self._lock:
            pending_finals = len(self._final_queue)
        self.inference_stats.emit(elapsed, pending_finals)

        if seg is not None:
            if utterance.channel == "mic":
                seg.speaker_id = "mic"
            else:
                _, diarizer = self._ensure_diarizer()
                if diarizer is not None:
                    with self._diarizer_lock:
                        spk_id, spk_label = diarizer.assign(
                            utterance.audio,
                            utterance.start_sec,
                            is_interim=utterance.is_interim,
                        )
                    seg.speaker_id = spk_id
                    seg.speaker = spk_label
                else:
                    seg.speaker_id = "remote"

            if utterance.is_interim:
                self.interim_ready.emit(seg)
            else:
                self.segment_ready.emit(seg)

    def _handle_retranscribe(self, req: dict) -> None:
        if not self._engine.is_loaded:
            self.retranscribe_error.emit("Whisper model is not loaded yet.")
            return
        try:
            all_segments: list[TranscriptSegment] = []
            mic_wav: Path | None = req.get("mic_wav")
            remote_wav: Path | None = req.get("remote_wav")
            lang: str | None = req.get("language")
            custom_names: dict[str, str] = req.get("custom_names") or {}

            if mic_wav is not None and mic_wav.is_file():
                self.retranscribe_progress.emit(f"Transcribing {req['mic_label']} audio...", 0)
                mic_segs = self._engine.transcribe_file(
                    mic_wav,
                    channel="mic",
                    speaker=custom_names.get("mic", req["mic_label"]),
                    language=lang,
                    progress_cb=lambda pct: self.retranscribe_progress.emit(
                        f"Polishing {req['mic_label']} audio...", pct // 2
                    ),
                )
                for s in mic_segs:
                    s.speaker_id = "mic"
                all_segments.extend(mic_segs)

            if remote_wav is not None and remote_wav.is_file():
                self.retranscribe_progress.emit(f"Transcribing {req['remote_label']} audio...", 50)
                remote_segs = self._engine.transcribe_file(
                    remote_wav,
                    channel="remote",
                    speaker=req["remote_label"],
                    language=lang,
                    progress_cb=lambda pct: self.retranscribe_progress.emit(
                        f"Polishing {req['remote_label']} audio...", 50 + (pct // 2)
                    ),
                )
                embedder, _ = self._ensure_diarizer()
                if embedder is not None and remote_segs:
                    self.retranscribe_progress.emit("Diarizing remote speakers...", 95)
                    with self._diarizer_lock:
                        threshold = self._diarize_threshold
                        max_spk = self._diarize_max_speakers
                    remote_segs = diarize_offline_segments(
                        remote_wav,
                        remote_segs,
                        embedder,
                        base_label=req["remote_label"],
                        similarity_threshold=threshold,
                        max_speakers=max_spk,
                        custom_names=custom_names,
                    )
                else:
                    for s in remote_segs:
                        s.speaker_id = "remote"
                        if "remote" in custom_names:
                            s.speaker = custom_names["remote"]
                all_segments.extend(remote_segs)

            ordered = sort_segments(all_segments)
            self.retranscribe_progress.emit("Done", 100)
            self.retranscribe_done.emit(ordered)
        except Exception as exc:
            logger.exception("Full-file re-transcription failed")
            self.retranscribe_error.emit(str(exc))
