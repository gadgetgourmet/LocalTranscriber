"""Tests for PCM resampling, dB metering, VAD utterance segmentation, and WAV synchronization."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from local_transcriber.audio.resample import (
    TARGET_SAMPLE_RATE,
    compute_rms_db,
    pcm_bytes_to_mono_16k,
    rms_to_meter_level,
)
from local_transcriber.audio.vad import FRAME_SAMPLES, UtteranceSegmenter
from local_transcriber.storage.recorder import SessionRecorder


class _FakeDetector:
    """Deterministic speech probability detector based on RMS amplitude for unit tests."""

    def __init__(self, threshold_amp: float = 0.05) -> None:
        self._threshold = threshold_amp

    def speech_prob(self, frame_512: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame_512, dtype=np.float32))))
        return 0.9 if rms >= self._threshold else 0.05


def _sine_wave(freq_hz: float, duration_sec: float, sr: int = TARGET_SAMPLE_RATE, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_resample_stereo_48k_float32_and_6ch_44k_int16() -> None:
    # 1.0 s of 48 kHz stereo float32
    n_48k = 48000
    t = np.arange(n_48k, dtype=np.float32) / 48000.0
    left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=1).astype(np.float32)

    mono_16k = pcm_bytes_to_mono_16k(stereo.tobytes(), sample_rate=48000, channels=2, sample_format="float32")
    assert mono_16k.dtype == np.float32
    assert abs(mono_16k.size - TARGET_SAMPLE_RATE) <= 4
    assert compute_rms_db(mono_16k) > -15.0
    assert 0.5 < rms_to_meter_level(mono_16k) <= 1.0

    # 0.5 s of 44.1 kHz 6-channel int16
    n_44k = 22050
    six_ch = np.zeros((n_44k, 6), dtype=np.int16)
    six_ch[:, 0] = 8000
    six_ch[:, 1] = 8000
    mono_from_6ch = pcm_bytes_to_mono_16k(six_ch.tobytes(), sample_rate=44100, channels=6, sample_format="int16")
    assert abs(mono_from_6ch.size - 8000) <= 4
    assert np.all(np.isfinite(mono_from_6ch))

    # Silence floor
    zeros = np.zeros(1600, dtype=np.float32)
    assert compute_rms_db(zeros) <= -89.0
    assert rms_to_meter_level(zeros) == 0.0


def test_utterance_segmenter_preroll_watchdog_silence_and_interims() -> None:
    seg = UtteranceSegmenter(
        channel="remote",
        speaker="Remote",
        vad_threshold=0.5,
        silence_duration_ms=700,
        min_speech_ms=300,
        max_segment_sec=15.0,
        pre_roll_sec=0.32,
        interim_captions=True,
        detector=_FakeDetector(),  # type: ignore[arg-type]
    )

    # 1.0s initial silence -> fills pre-roll, nothing emitted
    out = seg.feed(np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32))
    assert out == []

    # 2.5s active speech -> should emit at least 1 interim utterance around 2.0s
    speech = _sine_wave(300.0, 2.5)
    out = seg.feed(speech)
    interims = [u for u in out if u.is_interim]
    assert len(interims) >= 1
    assert interims[0].channel == "remote"

    # Simulate WASAPI loopback watchdog injecting 1.0s of zero-filled silence
    # after speaker pauses -> must flush final Utterance cleanly!
    watchdog_zeros = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    out_after = seg.feed(watchdog_zeros)
    finals = [u for u in out_after if not u.is_interim]
    assert len(finals) == 1
    final_utt = finals[0]
    assert final_utt.utterance_id == interims[0].utterance_id
    # Start time must include pre-roll (< 1.0s) and end time around ~3.65s
    assert final_utt.start_sec < 0.85
    assert 3.4 <= final_utt.end_sec <= 4.0


def test_utterance_segmenter_splits_at_max_segment_sec() -> None:
    seg = UtteranceSegmenter(
        channel="mic",
        speaker="You",
        vad_threshold=0.5,
        silence_duration_ms=700,
        min_speech_ms=300,
        max_segment_sec=4.0,
        interim_captions=False,
        detector=_FakeDetector(),  # type: ignore[arg-type]
    )

    # 4.5s continuous speech with a quiet dip at 3.2s
    long_speech = _sine_wave(250.0, 4.5, amp=0.3)
    dip_start = int(3.2 * TARGET_SAMPLE_RATE)
    dip_end = int(3.35 * TARGET_SAMPLE_RATE)
    long_speech[dip_start:dip_end] *= 0.05  # quiet dip inside last 2s window

    emitted = seg.feed(long_speech)
    assert len(emitted) == 1
    assert not emitted[0].is_interim
    assert 2.8 <= (emitted[0].end_sec - emitted[0].start_sec) <= 4.0

    # Flushing remaining tail produces second utterance
    tail = seg.flush()
    assert tail is not None
    assert tail.audio.size >= FRAME_SAMPLES


def test_session_recorder_keeps_wav_lengths_aligned(tmp_path: Path) -> None:
    rec = SessionRecorder(
        output_root=tmp_path,
        title="Sync Test",
        model_name="tiny",
        compute_type="float16",
        device="cuda",
        language="en",
        device_mic="Test Mic",
        device_remote="Test Speakers",
        save_audio=True,
    )

    # Mic receives 3.0s continuous audio; Remote only receives 1.0s then silence watchdog 2.0s
    mic_chunk = _sine_wave(220.0, 1.0, amp=0.1)
    for _ in range(3):
        rec.write_audio("mic", mic_chunk)

    rec.write_audio("remote", _sine_wave(440.0, 1.0, amp=0.1))
    # Simulate delayed/shorter remote trailing buffer before close() pads it
    rec.write_audio("remote", np.zeros(int(1.2 * TARGET_SAMPLE_RATE), dtype=np.float32))

    info = rec.close()
    assert info.duration_sec >= 2.99

    counts = {}
    for name in ("mic.wav", "remote.wav", "mixed.wav"):
        wav_path = rec.session_dir / name
        assert wav_path.is_file()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == TARGET_SAMPLE_RATE
            counts[name] = wf.getnframes()

    assert counts["mic.wav"] == 3 * TARGET_SAMPLE_RATE
    assert counts["remote.wav"] == counts["mic.wav"]
    assert counts["mixed.wav"] == counts["mic.wav"]


class _AlwaysSpeechDetector:
    """Detector returning high speech probability regardless of level (tests RMS noise gate)."""

    def speech_prob(self, frame_512: np.ndarray) -> float:  # noqa: ARG002
        return 0.95


def test_vad_rejects_short_bursts_and_quiet_background_noise() -> None:
    seg = UtteranceSegmenter(
        channel="mic",
        speaker="You",
        vad_threshold=0.55,
        noise_gate_db=-40.0,
        silence_duration_ms=500,
        min_speech_ms=300,
        pre_roll_sec=0.35,
        detector=_AlwaysSpeechDetector(),  # type: ignore[arg-type]
    )

    # 1. Quiet background hum (~ -52 dBFS) must NEVER trigger even if detector says 0.95
    quiet_noise = _sine_wave(120.0, 2.0, amp=0.0035)
    assert seg.feed(quiet_noise) == []
    assert seg.flush() is None

    # 2. Brief 128 ms noise pop (4 frames) above gate followed by silence:
    # Even with 350 ms pre-roll, active speech is only 128 ms (< 300 ms min_speech_ms) -> must NOT emit!
    pop = _sine_wave(300.0, 0.128, amp=0.25)
    silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    assert seg.feed(pop) == []
    assert seg.feed(silence) == []
    assert seg.flush() is None
