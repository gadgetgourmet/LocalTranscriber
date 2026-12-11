"""Tests for Apple Silicon MLX Whisper backend, macOS config defaults, and ScreenCaptureKit helper framing."""

from __future__ import annotations

import sys
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np

from local_transcriber.audio.capture import DualAudioCapture
from local_transcriber.audio.resample import TARGET_SAMPLE_RATE, float32_to_int16_pcm
from local_transcriber.config import AVAILABLE_MODELS, AppConfig
from local_transcriber.models import AudioDevice, Utterance
from local_transcriber.transcription.engine import MLX_MODEL_REPOS, WhisperEngine


def test_mlx_model_repos_and_apple_silicon_defaults() -> None:
    for model_name in AVAILABLE_MODELS:
        assert model_name in MLX_MODEL_REPOS
        assert MLX_MODEL_REPOS[model_name].startswith("mlx-community/")

    cfg_mlx = AppConfig.default_for_hardware(cuda_available=False, mlx_available=True)
    assert cfg_mlx.device == "mlx"
    assert cfg_mlx.model_name == "large-v3-turbo"
    assert cfg_mlx.compute_type == "float16"

    cfg_cpu = AppConfig.default_for_hardware(cuda_available=False, mlx_available=False)
    assert cfg_cpu.device == "cpu"
    assert cfg_cpu.model_name == "small"
    assert cfg_cpu.compute_type == "int8"


def test_whisper_engine_mlx_backend_with_mock(monkeypatch, tmp_path: Path) -> None:
    fake_mx = types.SimpleNamespace(
        float16="float16",
        metal=types.SimpleNamespace(is_available=lambda: True),
    )
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]
    fake_mlx_core = types.ModuleType("mlx.core")
    fake_mlx_core.float16 = "float16"  # type: ignore[attr-defined]
    fake_mlx_core.metal = fake_mx.metal  # type: ignore[attr-defined]

    load_calls: list[str] = []

    def _fake_load_model(repo: str, dtype=None):  # noqa: ARG001
        load_calls.append(repo)
        return object()

    def _fake_transcribe(audio, **kwargs):  # noqa: ARG001
        if isinstance(audio, str):
            return {
                "segments": [
                    {"start": 0.2, "end": 1.8, "text": "Testing Apple Silicon MLX.", "avg_logprob": -0.15, "no_speech_prob": 0.02},
                    {"start": 2.0, "end": 2.5, "text": "Thank you.", "avg_logprob": -0.65, "no_speech_prob": 0.40},
                ]
            }
        return {
            "segments": [
                {"start": 0.0, "end": 1.5, "text": "Hello from Mac.", "avg_logprob": -0.18, "no_speech_prob": 0.03}
            ]
        }

    fake_mlx_whisper = types.ModuleType("mlx_whisper")
    fake_mlx_whisper.transcribe = _fake_transcribe  # type: ignore[attr-defined]
    fake_mlx_load_models = types.ModuleType("mlx_whisper.load_models")
    fake_mlx_load_models.load_model = _fake_load_model  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx_whisper)
    monkeypatch.setitem(sys.modules, "mlx_whisper.load_models", fake_mlx_load_models)
    monkeypatch.setattr(
        "local_transcriber.transcription.engine.get_gpu_info",
        lambda: {
            "backend": "mlx",
            "cuda_available": False,
            "mlx_available": True,
            "gpu_available": True,
            "device_count": 1,
            "gpu_name": "Apple M3 Pro",
            "vram_mb": 18432,
            "dll_dirs": [],
            "error": "",
        },
    )

    engine = WhisperEngine()
    loaded = engine.load("large-v3-turbo", device="mlx", compute_type="float16")
    assert loaded["device"] == "mlx"
    assert loaded["gpu_name"] == "Apple M3 Pro"
    assert load_calls == ["mlx-community/whisper-large-v3-turbo"]

    t = np.arange(2 * TARGET_SAMPLE_RATE, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    speech = (0.25 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    utt = Utterance(channel="mic", speaker="You", start_sec=1.0, end_sec=3.0, audio=speech)
    seg = engine.transcribe_utterance(utt, language="en")
    assert seg is not None
    assert seg.text == "Hello from Mac."

    wav_path = tmp_path / "mlx_test.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(float32_to_int16_pcm(speech).tobytes())

    segs = engine.transcribe_file(wav_path, channel="remote", speaker="Remote", language="en")
    assert len(segs) == 1
    assert segs[0].text == "Testing Apple Silicon MLX."


def test_sck_helper_stdout_pcm_and_permission_error() -> None:
    # 1. Verify stdout Float32 PCM stream + READY sample-rate negotiation
    levels: list[float] = []
    chunks: list[np.ndarray] = []
    errors: list[str] = []

    cap = DualAudioCapture(
        on_level=lambda ch, lvl: levels.append(lvl) if ch == "remote" else None,
        on_audio_chunk=lambda ch, arr: chunks.append(arr) if ch == "remote" else None,
        on_error=lambda msg: errors.append(msg),
    )

    helper_script = (
        "import math, struct, sys, time; "
        "sys.stderr.write('READY {\"sample_rate\": 48000, \"channels\": 1}\\n'); sys.stderr.flush(); "
        "pcm = struct.pack('<' + 'f' * 9600, *(0.25 * math.sin(2.0 * math.pi * 440.0 * i / 48000.0) for i in range(9600))); "
        "sys.stdout.buffer.write(pcm); sys.stdout.buffer.flush(); "
        "time.sleep(0.5)"
    )

    dev = AudioDevice(
        index=-100,
        name="System Audio (macOS ScreenCaptureKit)",
        is_loopback=True,
        is_default=True,
        sample_rate=48000,
        channels=1,
        host_api="ScreenCaptureKit",
    )

    cap._mode = "record"
    cap._session_start_mono = time.monotonic()
    rt = cap._open_sck_helper_stream("remote", dev, [sys.executable, "-c", helper_script])
    cap._remote_rt = rt
    cap._stop_event.clear()
    cap._running = True
    cap._worker_thread = threading.Thread(target=cap._processor_loop, daemon=True)
    cap._worker_thread.start()

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not any(lvl > 0.2 for lvl in levels):
        time.sleep(0.05)
    cap.stop()

    assert not errors
    assert any(lvl > 0.2 for lvl in levels)
    total_samples = sum(c.size for c in chunks)
    # 9600 samples @ 48 kHz == ~3200 samples @ 16 kHz (plus optional silence watchdog padding)
    assert total_samples >= 3000

    # 2. Verify PERMISSION_DENIED stderr surfaces clear macOS settings guidance
    perm_errors: list[str] = []
    cap2 = DualAudioCapture(on_error=lambda msg: perm_errors.append(msg))
    perm_script = (
        "import sys; sys.stderr.write('PERMISSION_DENIED: User declined TCCs\\n'); sys.stderr.flush()"
    )
    rt2 = cap2._open_sck_helper_stream("remote", dev, [sys.executable, "-c", perm_script])
    cap2._remote_rt = rt2
    deadline2 = time.monotonic() + 3.0
    while time.monotonic() < deadline2 and not perm_errors:
        time.sleep(0.05)
    cap2.stop()

    assert len(perm_errors) == 1
    assert "Screen & System Audio Recording" in perm_errors[0]
