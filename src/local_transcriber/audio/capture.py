"""Synchronized dual-channel WASAPI audio capture (Mic + Loopback) with silence watchdog."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyaudiowpatch as pyaudio

from local_transcriber.audio.devices import find_device_by_name, list_audio_devices
from local_transcriber.audio.resample import (
    TARGET_SAMPLE_RATE,
    compute_rms_db,
    pcm_bytes_to_mono_16k,
    rms_to_meter_level,
)
from local_transcriber.audio.vad import UtteranceSegmenter
from local_transcriber.models import AudioDevice, ChannelType, Utterance

logger = logging.getLogger(__name__)

# If WASAPI loopback produces no callbacks for > 150 ms, inject zero-filled silence up to
# (expected_samples - 800) so UtteranceSegmenter flushes cleanly and WAVs stay aligned.
WATCHDOG_GAP_SEC = 0.15
WATCHDOG_MARGIN_SAMPLES = int(0.05 * TARGET_SAMPLE_RATE)  # 50 ms jitter margin = 800 samples
PROCESSOR_TICK_SEC = 0.05


@dataclass(slots=True)
class _StreamRuntime:
    channel: ChannelType
    device: AudioDevice
    sample_format: str
    stream: pyaudio.Stream | None
    raw_queue: queue.Queue[tuple[float, bytes]]
    samples_written: int = 0
    last_data_mono: float = 0.0
    last_rms_db: float = -90.0
    consecutive_errors: int = 0


class DualAudioCapture:
    """Captures microphone + WASAPI loopback audio simultaneously with sample-accurate alignment."""

    def __init__(
        self,
        *,
        on_level: Callable[[ChannelType, float], None] | None = None,
        on_utterance: Callable[[Utterance], None] | None = None,
        on_audio_chunk: Callable[[ChannelType, np.ndarray], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._on_level = on_level
        self._on_utterance = on_utterance
        self._on_audio_chunk = on_audio_chunk
        self._on_status = on_status
        self._on_error = on_error

        self._lock = threading.RLock()
        self._pa: pyaudio.PyAudio | None = None
        self._running = False
        self._paused = False
        self._mode = "monitor"  # "monitor" or "record"

        self._mic_rt: _StreamRuntime | None = None
        self._remote_rt: _StreamRuntime | None = None
        self._mic_seg: UtteranceSegmenter | None = None
        self._remote_seg: UtteranceSegmenter | None = None

        self._suppress_bleed = False
        self._bleed_ratio_db = 12.0

        self._session_start_mono = 0.0
        self._pause_started_mono = 0.0
        self._paused_total_sec = 0.0
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def elapsed_sec(self) -> float:
        if not self._running or self._session_start_mono <= 0.0:
            return 0.0
        now = self._pause_started_mono if self._paused else time.monotonic()
        return max(0.0, now - self._session_start_mono - self._paused_total_sec)

    def start(
        self,
        *,
        mode: str,
        mic_device: AudioDevice | None,
        remote_device: AudioDevice | None,
        mic_label: str = "You",
        remote_label: str = "Remote",
        vad_threshold: float = 0.55,
        noise_gate_db: float = -45.0,
        silence_duration_ms: int = 700,
        min_speech_ms: int = 300,
        max_segment_sec: float = 15.0,
        interim_captions: bool = True,
        suppress_speaker_bleed: bool = False,
        bleed_ratio_db: float = 12.0,
    ) -> None:
        with self._lock:
            self.stop()

            if mic_device is None and remote_device is None:
                raise RuntimeError("At least one audio source (Microphone or Speaker Loopback) must be enabled.")

            self._mode = mode
            self._paused = False
            self._paused_total_sec = 0.0
            self._pause_started_mono = 0.0
            self._suppress_bleed = suppress_speaker_bleed
            self._bleed_ratio_db = bleed_ratio_db

            self._pa = pyaudio.PyAudio()
            self._session_start_mono = time.monotonic()

            if mic_device is not None:
                self._mic_rt = self._open_channel_stream("mic", mic_device)
                if mode == "record":
                    self._mic_seg = UtteranceSegmenter(
                        channel="mic",
                        speaker=mic_label,
                        vad_threshold=vad_threshold,
                        noise_gate_db=noise_gate_db,
                        silence_duration_ms=silence_duration_ms,
                        min_speech_ms=min_speech_ms,
                        max_segment_sec=max_segment_sec,
                        interim_captions=interim_captions,
                    )
            if remote_device is not None:
                self._remote_rt = self._open_channel_stream("remote", remote_device)
                if mode == "record":
                    self._remote_seg = UtteranceSegmenter(
                        channel="remote",
                        speaker=remote_label,
                        vad_threshold=vad_threshold,
                        noise_gate_db=noise_gate_db,
                        silence_duration_ms=silence_duration_ms,
                        min_speech_ms=min_speech_ms,
                        max_segment_sec=max_segment_sec,
                        interim_captions=interim_captions,
                    )

            self._stop_event.clear()
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._processor_loop,
                name="AudioProcessorThread",
                daemon=True,
            )
            self._worker_thread.start()

    def _open_channel_stream(self, channel: ChannelType, device: AudioDevice) -> _StreamRuntime:
        assert self._pa is not None
        raw_queue: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=250)

        def make_callback():
            def _cb(in_data, frame_count, time_info, status_flags):  # noqa: ARG001
                if in_data:
                    ts = time.monotonic()
                    try:
                        raw_queue.put_nowait((ts, bytes(in_data)))
                    except queue.Full:
                        # Drop oldest frame rather than stalling the WASAPI C callback.
                        try:
                            raw_queue.get_nowait()
                            raw_queue.put_nowait((ts, bytes(in_data)))
                        except Exception:
                            pass
                return (None, pyaudio.paContinue)

            return _cb

        last_exc: Exception | None = None
        for fmt_name, pa_fmt in (("float32", pyaudio.paFloat32), ("int16", pyaudio.paInt16)):
            try:
                frames_per_buf = max(256, int(round(device.sample_rate * 0.032)))
                stream = self._pa.open(
                    format=pa_fmt,
                    channels=device.channels,
                    rate=device.sample_rate,
                    input=True,
                    input_device_index=device.index,
                    frames_per_buffer=frames_per_buf,
                    stream_callback=make_callback(),
                )
                stream.start_stream()
                return _StreamRuntime(
                    channel=channel,
                    device=device,
                    sample_format=fmt_name,
                    stream=stream,
                    raw_queue=raw_queue,
                    last_data_mono=time.monotonic(),
                )
            except Exception as exc:
                last_exc = exc

        raise RuntimeError(
            f"Failed to open {channel} device '{device.name}' "
            f"({device.sample_rate} Hz, {device.channels} ch): {last_exc}"
        )

    def pause(self) -> None:
        with self._lock:
            if not self._running or self._paused:
                return
            self._paused = True
            self._pause_started_mono = time.monotonic()
            for rt in (self._mic_rt, self._remote_rt):
                if rt and rt.stream:
                    try:
                        rt.stream.stop_stream()
                    except Exception:
                        pass
            self._emit_level("mic", 0.0)
            self._emit_level("remote", 0.0)

    def resume(self) -> None:
        with self._lock:
            if not self._running or not self._paused:
                return
            now = time.monotonic()
            self._paused_total_sec += max(0.0, now - self._pause_started_mono)
            self._paused = False
            for rt in (self._mic_rt, self._remote_rt):
                if rt:
                    rt.last_data_mono = now
                    # Drain any stale buffered chunks
                    while not rt.raw_queue.empty():
                        try:
                            rt.raw_queue.get_nowait()
                        except queue.Empty:
                            break
                    if rt.stream:
                        try:
                            rt.stream.start_stream()
                        except Exception:
                            pass

    def stop(self) -> None:
        with self._lock:
            if not self._running and self._pa is None:
                return
            self._running = False
            self._paused = False
            self._stop_event.set()
            worker = self._worker_thread
            self._worker_thread = None

        if worker and worker.is_alive():
            worker.join(timeout=2.0)

        with self._lock:
            # Drain any remaining audio and flush active utterances when stopping a recording.
            if self._mode == "record":
                for rt, seg in ((self._mic_rt, self._mic_seg), (self._remote_rt, self._remote_seg)):
                    if rt is not None:
                        self._drain_runtime(rt, seg, suppress_trigger=False)
                    if seg is not None:
                        final_utt = seg.flush()
                        if final_utt is not None and self._on_utterance is not None:
                            self._on_utterance(final_utt)

            for rt in (self._mic_rt, self._remote_rt):
                if rt and rt.stream is not None:
                    try:
                        rt.stream.stop_stream()
                    except Exception:
                        pass
                    try:
                        rt.stream.close()
                    except Exception:
                        pass

            self._mic_rt = None
            self._remote_rt = None
            self._mic_seg = None
            self._remote_seg = None

            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None

            self._emit_level("mic", 0.0)
            self._emit_level("remote", 0.0)

    def _processor_loop(self) -> None:
        while not self._stop_event.wait(PROCESSOR_TICK_SEC):
            if self._paused:
                continue

            now = time.monotonic()
            active_sec = max(0.0, now - self._session_start_mono - self._paused_total_sec)
            expected_samples = int(round(active_sec * TARGET_SAMPLE_RATE))

            # Process remote first so remote_rms_db is current for optional mic bleed guard.
            if self._remote_rt is not None:
                self._step_channel(self._remote_rt, self._remote_seg, now, expected_samples, suppress=False)

            if self._mic_rt is not None:
                suppress_mic = False
                if (
                    self._suppress_bleed
                    and self._remote_rt is not None
                    and self._remote_rt.last_rms_db > -35.0
                    and self._mic_rt.last_rms_db < (self._remote_rt.last_rms_db - self._bleed_ratio_db)
                ):
                    suppress_mic = True
                self._step_channel(self._mic_rt, self._mic_seg, now, expected_samples, suppress=suppress_mic)

    def _step_channel(
        self,
        rt: _StreamRuntime,
        seg: UtteranceSegmenter | None,
        now: float,
        expected_samples: int,
        suppress: bool,
    ) -> None:
        drained = self._drain_runtime(rt, seg, suppress_trigger=suppress, expected_samples=expected_samples)
        if not drained:
            # Watchdog: WASAPI loopback stops firing callbacks when no app plays sound.
            gap_sec = now - rt.last_data_mono
            if gap_sec >= WATCHDOG_GAP_SEC:
                rt.last_rms_db = -90.0
                self._emit_level(rt.channel, 0.0)
                if self._mode == "record":
                    target_samples = max(rt.samples_written, expected_samples - WATCHDOG_MARGIN_SAMPLES)
                    missing = target_samples - rt.samples_written
                    if missing > 0:
                        zeros = np.zeros(missing, dtype=np.float32)
                        self._deliver_samples(rt, seg, zeros, suppress_trigger=False)

        # Check stream health (e.g., if Zoom or Windows switched sample rate / unplugged headset).
        if rt.stream is not None:
            try:
                is_active = rt.stream.is_active()
            except Exception:
                is_active = False
            if not is_active and not self._paused:
                rt.consecutive_errors += 1
                if rt.consecutive_errors >= 20:  # ~1s inactive -> attempt reconnect
                    rt.consecutive_errors = 0
                    self._attempt_reconnect(rt)
            else:
                rt.consecutive_errors = 0

    def _drain_runtime(
        self,
        rt: _StreamRuntime,
        seg: UtteranceSegmenter | None,
        suppress_trigger: bool,
        expected_samples: int | None = None,
    ) -> bool:
        chunks: list[bytes] = []
        last_ts = rt.last_data_mono
        while True:
            try:
                ts, raw = rt.raw_queue.get_nowait()
                chunks.append(raw)
                last_ts = ts
            except queue.Empty:
                break

        if not chunks:
            return False

        rt.last_data_mono = last_ts
        mono = pcm_bytes_to_mono_16k(
            b"".join(chunks),
            sample_rate=rt.device.sample_rate,
            channels=rt.device.channels,
            sample_format=rt.sample_format,
        )
        if mono.size == 0:
            return False

        rt.last_rms_db = compute_rms_db(mono)
        self._emit_level(rt.channel, rms_to_meter_level(mono))

        if self._mode == "record":
            # If this channel woke up after a long silent gap, pad zeros so timeline stays aligned.
            if expected_samples is not None:
                gap_samples = expected_samples - rt.samples_written - mono.size
                if gap_samples > int(0.16 * TARGET_SAMPLE_RATE):
                    zeros = np.zeros(gap_samples, dtype=np.float32)
                    self._deliver_samples(rt, seg, zeros, suppress_trigger=False)

            self._deliver_samples(rt, seg, mono, suppress_trigger=suppress_trigger)

        return True

    def _deliver_samples(
        self,
        rt: _StreamRuntime,
        seg: UtteranceSegmenter | None,
        samples: np.ndarray,
        suppress_trigger: bool,
    ) -> None:
        rt.samples_written += samples.size
        if self._on_audio_chunk is not None:
            self._on_audio_chunk(rt.channel, samples)
        if seg is not None:
            utterances = seg.feed(samples, suppress_trigger=suppress_trigger)
            if utterances and self._on_utterance is not None:
                for utt in utterances:
                    self._on_utterance(utt)

    def _attempt_reconnect(self, rt: _StreamRuntime) -> None:
        if self._pa is None or not self._running:
            return
        label = "Microphone" if rt.channel == "mic" else "Speaker Loopback"
        self._emit_status(f"Reconnecting {label} ({rt.device.name})...")
        try:
            if rt.stream is not None:
                try:
                    rt.stream.close()
                except Exception:
                    pass
                rt.stream = None

            # Refresh PyAudio device list in case Windows re-indexed after headset/Zoom reset.
            self._pa.terminate()
            self._pa = pyaudio.PyAudio()
            mics, loopbacks = list_audio_devices()
            pool = loopbacks if rt.channel == "remote" else mics
            updated = find_device_by_name(pool, rt.device.name)
            if updated is None:
                raise RuntimeError(f"Device '{rt.device.name}' is no longer available.")

            new_rt = self._open_channel_stream(rt.channel, updated)
            new_rt.samples_written = rt.samples_written
            if rt.channel == "mic":
                self._mic_rt = new_rt
            else:
                self._remote_rt = new_rt
            self._emit_status(f"Reconnected {label}: {updated.name}")
        except Exception as exc:
            logger.warning("Reconnect failed for %s: %s", rt.channel, exc)
            if self._on_error is not None:
                self._on_error(f"{label} stream interrupted: {exc}")

    def _emit_level(self, channel: ChannelType, level: float) -> None:
        if self._on_level is not None:
            self._on_level(channel, level)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            self._on_status(message)
