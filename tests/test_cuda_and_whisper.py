"""Real CUDA DLL registration and faster-whisper GPU smoke test."""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from local_transcriber.audio.resample import TARGET_SAMPLE_RATE, float32_to_int16_pcm
from local_transcriber.cuda_setup import configure_cuda_dlls, get_gpu_info
from local_transcriber.models import Utterance
from local_transcriber.transcription.engine import WhisperEngine, _is_hallucination


def test_cuda_dlls_and_device_count() -> None:
    dirs = configure_cuda_dlls()
    info = get_gpu_info()
    if os.environ.get("LOCAL_TRANSCRIBER_CPU_CI") == "1" and not info["cuda_available"]:
        pytest.skip("Skipping CUDA DLL/device assertion on CPU-only CI runner.")

    dir_strs = [str(d).lower() for d in dirs]
    assert any("cublas" in d for d in dir_strs)
    assert any("cudnn" in d for d in dir_strs)

    assert info["cuda_available"] is True
    assert info["device_count"] >= 1


def test_whisper_gpu_float16_smoke(tmp_path: Path) -> None:
    if os.environ.get("LOCAL_TRANSCRIBER_CPU_CI") == "1" and not get_gpu_info()["cuda_available"]:
        pytest.skip("Skipping CUDA float16 Whisper smoke test on CPU-only CI runner.")

    engine = WhisperEngine()
    loaded = engine.load("tiny", device="cuda", compute_type="float16")
    assert loaded["device"] == "cuda"
    assert loaded["compute_type"] == "float16"

    # 2 seconds of low-amplitude synthetic tone (verifies full CUDA/cuDNN kernel execution without crash)
    t = np.arange(2 * TARGET_SAMPLE_RATE, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    audio = (0.05 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    utt = Utterance(
        channel="mic",
        speaker="You",
        start_sec=0.0,
        end_sec=2.0,
        audio=audio,
        is_interim=False,
        utterance_id="smoke1",
    )
    # Should execute cleanly on GPU (may return None or empty filtered text on a pure sine wave)
    _ = engine.transcribe_utterance(utt, language="en")

    # Also exercise transcribe_file path on a real WAV file
    wav_path = tmp_path / "test.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(float32_to_int16_pcm(audio).tobytes())

    segs = engine.transcribe_file(wav_path, channel="mic", speaker="You", language="en")
    assert isinstance(segs, list)


def test_hallucination_filter_blocks_noise_thank_you_and_bye() -> None:
    # Classic background-noise ghosts
    assert _is_hallucination("Thank you.", avg_logprob=-0.45, no_speech_prob=0.35, audio_rms_db=-42.0)
    assert _is_hallucination("Bye.", avg_logprob=-0.60, no_speech_prob=0.10, audio_rms_db=-28.0)
    assert _is_hallucination("Thank you.", avg_logprob=-0.30, no_speech_prob=0.08, audio_rms_db=-44.0)
    assert _is_hallucination("Thanks for watching!", avg_logprob=-0.20, no_speech_prob=0.20, audio_rms_db=-25.0)
    # High standalone no_speech_prob even with decent logprob
    assert _is_hallucination("Random noise text", avg_logprob=-0.40, no_speech_prob=0.72, audio_rms_db=-25.0)

    # Clear real speech into mic passes cleanly
    assert not _is_hallucination("Thank you.", avg_logprob=-0.20, no_speech_prob=0.05, audio_rms_db=-22.0)
    assert not _is_hallucination("Bye.", avg_logprob=-0.22, no_speech_prob=0.04, audio_rms_db=-24.0)
    assert not _is_hallucination("Let's review the roadmap.", avg_logprob=-0.25, no_speech_prob=0.05, audio_rms_db=-25.0)
