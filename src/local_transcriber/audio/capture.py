"""Synchronized dual-channel audio capture (Windows WASAPI + macOS ScreenCaptureKit/CoreAudio)."""

from __future__ import annotations

import json
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

if sys.platform == "win32":
    import pyaudiowpatch as pyaudio
else:
    pyaudio = None  # type: ignore[assignment]

from local_transcriber.audio.devices import (
    MACOS_SYSTEM_AUDIO_INDEX,
    find_device_by_name,
    list_audio_devices,
)
from local_transcriber.audio.resample import (
    TARGET_SAMPLE_RATE,
    compute_rms_db,
    pcm_bytes_to_mono_16k,
    rms_to_meter_level,
)
from local_transcriber.audio.vad import UtteranceSegmenter
from local_transcriber.models import AudioDevice, ChannelType, Utterance

logger = logging.getLogger(__name__)

# If loopback produces no callbacks for > 150 ms, inject zero-filled silence up to
# (expected_samples - 800) so UtteranceSegmenter flushes cleanly and WAVs stay aligned.
WATCHDOG_GAP_SEC = 0.15
WATCHDOG_MARGIN_SAMPLES = int(0.05 * TARGET_SAMPLE_RATE)  # 50 ms jitter margin = 800 samples
PROCESSOR_TICK_SEC = 0.05


def find_macos_audio_helper() -> Path | None:
    """Locate the compiled ScreenCaptureKit helper binary on macOS."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "bin" / "LocalTranscriberAudioHelper")
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend(
        [
            exe_dir / "LocalTranscriberAudioHelper",
            exe_dir.parent / "Resources" / "bin" / "LocalTranscriberAudioHelper",
            exe_dir.parent / "Frameworks" / "bin" / "LocalTranscriberAudioHelper",
            Path(__file__).resolve().parents[3] / "build" / "macos" / "LocalTranscriberAudioHelper",
        ]
    )
    which_path = shutil.which("LocalTranscriberAudioHelper")
    if which_path:
        candidates.append(Path(which_path))

    for p in candidates:
        if p.is_file():
            return p
    return None


@dataclass(slots=True)
class _StreamRuntime:
    channel: ChannelType
    device: AudioDevice
    sample_format: str
    backend: str  # "pyaudio", "sounddevice", "sck_helper"
    stream: Any
    raw_queue: queue.Queue[tuple[float, bytes]]
    process: subprocess.Popen[bytes] | None = None
    helper_stop: threading.Event | None = None
    paused: bool = False
    sample_rate_override: int = 0
    samples_written: int = 0
    last_data_mono: float = 0.0
    last_rms_db: float = -90.0
    consecutive_errors: int = 0
    threads: list[threading.Thread] = field(default_factory=list)


class DualAudioCapture:
    """Captures microphone + system/loopback audio simultaneously with sample-accurate alignment."""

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
        self._pa: Any = None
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
                raise RuntimeError("At least one audio source (Microphone or System Audio) must be enabled.")

            self._mode = mode
            self._paused = False
            self._paused_total_sec = 0.0
            self._pause_started_mono = 0.0
            self._suppress_bleed = suppress_speaker_bleed
            self._bleed_ratio_db = bleed_ratio_db

            if sys.platform == "win32" and pyaudio is not None:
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

    @staticmethod
    def _enqueue_raw(raw_queue: queue.Queue[tuple[float, bytes]], data: bytes) -> None:
        ts = time.monotonic()
        try:
            raw_queue.put_nowait((ts, data))
        except queue.Full:
            try:
                raw_queue.get_nowait()
                raw_queue.put_nowait((ts, data))
            except Exception:
                pass

    def _open_channel_stream(self, channel: ChannelType, device: AudioDevice) -> _StreamRuntime:
        if sys.platform == "darwin":
            if device.is_loopback and (
                device.index == MACOS_SYSTEM_AUDIO_INDEX or device.host_api == "ScreenCaptureKit"
            ):
                helper = find_macos_audio_helper()
                if helper is None:
                    raise RuntimeError(
                        "macOS ScreenCaptureKit helper binary (LocalTranscriberAudioHelper) was not found. "
                        "Build it with packaging/build_macos.sh or select a virtual loopback device like BlackHole."
                    )
                return self._open_sck_helper_stream(channel, device, [str(helper)])
            return self._open_sounddevice_stream(channel, device)
        return self._open_pyaudio_stream(channel, device)

    def _open_pyaudio_stream(self, channel: ChannelType, device: AudioDevice) -> _StreamRuntime:
        assert self._pa is not None and pyaudio is not None
        raw_queue: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=250)

        def make_callback():
            def _cb(in_data, frame_count, time_info, status_flags):  # noqa: ARG001
                if in_data:
                    self._enqueue_raw(raw_queue, bytes(in_data))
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
                    backend="pyaudio",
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

    def _open_sounddevice_stream(self, channel: ChannelType, device: AudioDevice) -> _StreamRuntime:
        import sounddevice as sd

        raw_queue: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=250)
        last_exc: Exception | None = None

        for fmt_name in ("float32", "int16"):
            try:
                blocksize = max(256, int(round(device.sample_rate * 0.032)))

                def _cb(indata, frames, time_info, status):  # noqa: ARG001
                    if indata:
                        self._enqueue_raw(raw_queue, bytes(indata))

                stream = sd.RawInputStream(
                    device=device.index,
                    channels=device.channels,
                    samplerate=device.sample_rate,
                    dtype=fmt_name,
                    blocksize=blocksize,
                    callback=_cb,
                )
                stream.start()
                return _StreamRuntime(
                    channel=channel,
                    device=device,
                    sample_format=fmt_name,
                    backend="sounddevice",
                    stream=stream,
                    raw_queue=raw_queue,
                    last_data_mono=time.monotonic(),
                )
            except Exception as exc:
                last_exc = exc

        raise RuntimeError(
            f"Failed to open macOS audio device '{device.name}' "
            f"({device.sample_rate} Hz, {device.channels} ch): {last_exc}"
        )

    def _open_sck_helper_stream(
        self,
        channel: ChannelType,
        device: AudioDevice,
        cmd: list[str],
    ) -> _StreamRuntime:
        raw_queue: queue.Queue[tuple[float, bytes]] = queue.Queue(maxsize=250)
        helper_stop = threading.Event()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        rt = _StreamRuntime(
            channel=channel,
            device=device,
            sample_format="float32",
            backend="sck_helper",
            stream=None,
            raw_queue=raw_queue,
            process=proc,
            helper_stop=helper_stop,
            sample_rate_override=device.sample_rate,
            last_data_mono=time.monotonic(),
        )

        # ~32ms of 48kHz mono float32 = 1536 * 4 = 6144 bytes
        chunk_bytes = max(1024, int(round(device.sample_rate * 0.032)) * max(1, device.channels) * 4)

        def _read_stdout() -> None:
            stdout = proc.stdout
            if stdout is None:
                return
            try:
                while not helper_stop.is_set():
                    data = stdout.read(chunk_bytes)
                    if not data:
                        break
                    if not rt.paused:
                        self._enqueue_raw(raw_queue, data)
            except Exception:
                pass

        def _read_stderr() -> None:
            stderr = proc.stderr
            if stderr is None:
                return
            try:
                for raw_line in iter(stderr.readline, b""):
                    if helper_stop.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("READY "):
                        try:
                            meta = json.loads(line[6:].strip())
                            sr = int(meta.get("sample_rate", 0))
                            if sr >= 8000:
                                rt.sample_rate_override = sr
                        except Exception:
                            pass
                    elif line.startswith("PERMISSION_DENIED:"):
                        msg = (
                            "macOS System Audio permission denied. Enable LocalTranscriber under "
                            "System Settings -> Privacy & Security -> Screen & System Audio Recording."
                        )
                        if self._on_error is not None:
                            self._on_error(msg)
                    elif line.startswith("ERROR:"):
                        if self._on_error is not None:
                            self._on_error(f"System Audio capture error: {line[6:].strip()}")
            except Exception:
                pass

        t_out = threading.Thread(target=_read_stdout, name="SCKStdoutThread", daemon=True)
        t_err = threading.Thread(target=_read_stderr, name="SCKStderrThread", daemon=True)
        t_out.start()
        t_err.start()
        rt.threads.extend([t_out, t_err])
        return rt

    def pause(self) -> None:
        with self._lock:
            if not self._running or self._paused:
                return
            self._paused = True
            self._pause_started_mono = time.monotonic()
            for rt in (self._mic_rt, self._remote_rt):
                if not rt:
                    continue
                rt.paused = True
                if rt.backend == "pyaudio" and rt.stream:
                    try:
                        rt.stream.stop_stream()
                    except Exception:
                        pass
                elif rt.backend == "sounddevice" and rt.stream:
                    try:
                        rt.stream.stop()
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
                if not rt:
                    continue
                rt.paused = False
                rt.last_data_mono = now
                while not rt.raw_queue.empty():
                    try:
                        rt.raw_queue.get_nowait()
                    except queue.Empty:
                        break
                if rt.backend == "pyaudio" and rt.stream:
                    try:
                        rt.stream.start_stream()
                    except Exception:
                        pass
                elif rt.backend == "sounddevice" and rt.stream:
                    try:
                        rt.stream.start()
                    except Exception:
                        pass

    def _close_runtime(self, rt: _StreamRuntime | None) -> None:
        if rt is None:
            return
        if rt.helper_stop is not None:
            rt.helper_stop.set()
        if rt.process is not None:
            try:
                rt.process.terminate()
                rt.process.wait(timeout=1.5)
            except Exception:
                try:
                    rt.process.kill()
                except Exception:
                    pass
            for pipe in (rt.process.stdout, rt.process.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        if rt.stream is not None:
            if rt.backend == "pyaudio":
                try:
                    rt.stream.stop_stream()
                except Exception:
                    pass
                try:
                    rt.stream.close()
                except Exception:
                    pass
            elif rt.backend == "sounddevice":
                try:
                    rt.stream.stop()
                except Exception:
                    pass
                try:
                    rt.stream.close()
                except Exception:
                    pass

    def stop(self) -> None:
        with self._lock:
            if not self._running and self._pa is None and self._mic_rt is None and self._remote_rt is None:
                return
            self._running = False
            self._paused = False
            self._stop_event.set()
            worker = self._worker_thread
            self._worker_thread = None

        if worker and worker.is_alive():
            worker.join(timeout=2.0)

        with self._lock:
            if self._mode == "record":
                for rt, seg in ((self._mic_rt, self._mic_seg), (self._remote_rt, self._remote_seg)):
                    if rt is not None:
                        self._drain_runtime(rt, seg, suppress_trigger=False)
                    if seg is not None:
                        final_utt = seg.flush()
                        if final_utt is not None and self._on_utterance is not None:
                            self._on_utterance(final_utt)

            self._close_runtime(self._mic_rt)
            self._close_runtime(self._remote_rt)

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

    def _is_runtime_active(self, rt: _StreamRuntime) -> bool:
        if rt.backend == "sck_helper":
            return rt.process is not None and rt.process.poll() is None
        if rt.stream is None:
            return False
        try:
            if rt.backend == "pyaudio":
                return bool(rt.stream.is_active())
            if rt.backend == "sounddevice":
                return bool(rt.stream.active)
        except Exception:
            return False
        return False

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

        if not self._paused and not self._is_runtime_active(rt):
            rt.consecutive_errors += 1
            if rt.consecutive_errors >= 20:
                rt.consecutive_errors = 0
                if rt.backend != "sck_helper":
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
        sr = rt.sample_rate_override or rt.device.sample_rate
        mono = pcm_bytes_to_mono_16k(
            b"".join(chunks),
            sample_rate=sr,
            channels=rt.device.channels,
            sample_format=rt.sample_format,
        )
        if mono.size == 0:
            return False

        rt.last_rms_db = compute_rms_db(mono)
        self._emit_level(rt.channel, rms_to_meter_level(mono))

        if self._mode == "record":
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
        if not self._running:
            return
        label = "Microphone" if rt.channel == "mic" else "System / Meeting Audio"
        self._emit_status(f"Reconnecting {label} ({rt.device.name})...")
        try:
            self._close_runtime(rt)
            if self._pa is not None and pyaudio is not None:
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
