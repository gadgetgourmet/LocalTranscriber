"""Tests for online speaker diarization, offline agglomerative clustering, and real sherpa-onnx embeddings."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from local_transcriber.audio.resample import TARGET_SAMPLE_RATE, float32_to_int16_pcm
from local_transcriber.diarization.diarizer import (
    OnlineSpeakerDiarizer,
    SpeakerEmbedder,
    diarize_offline_segments,
    ensure_speaker_model,
)
from local_transcriber.models import TranscriptSegment


class _OrthogonalEmbedder:
    """Deterministic fake embedder encoding speaker identity in signal frequency."""

    def extract(self, audio_16k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray | None:
        if audio_16k.size < int(0.3 * sample_rate):
            return None
        fft = np.abs(np.fft.rfft(audio_16k))
        freqs = np.fft.rfftfreq(audio_16k.size, d=1.0 / sample_rate)
        peak_freq = float(freqs[int(np.argmax(fft))])

        vec = np.zeros(8, dtype=np.float32)
        if peak_freq < 280.0:
            vec[0] = 1.0
        elif peak_freq < 480.0:
            vec[1] = 1.0
        elif peak_freq < 750.0:
            vec[2] = 1.0
        else:
            vec[3] = 1.0
        return vec


def _tone(freq_hz: float, duration_sec: float) -> np.ndarray:
    t = np.arange(int(round(duration_sec * TARGET_SAMPLE_RATE)), dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    return (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_online_speaker_diarizer_clustering_interims_and_rename() -> None:
    diarizer = OnlineSpeakerDiarizer(
        _OrthogonalEmbedder(),
        base_label="Remote",
        similarity_threshold=0.60,
        max_speakers=3,
        min_embed_sec=0.75,
    )

    # Speaker 1 (200 Hz)
    sid1, lbl1 = diarizer.assign(_tone(200.0, 1.5), timestamp_sec=1.0)
    assert (sid1, lbl1) == ("remote_1", "Remote 1")

    # Interim caption for Speaker 2 (380 Hz) must NOT create a new cluster
    sid_int, _ = diarizer.assign(_tone(380.0, 1.5), timestamp_sec=3.0, is_interim=True)
    assert sid_int == "remote_1"

    # Final utterance for Speaker 2 -> creates remote_2
    sid2, lbl2 = diarizer.assign(_tone(380.0, 1.5), timestamp_sec=3.0, is_interim=False)
    assert (sid2, lbl2) == ("remote_2", "Remote 2")

    # Short (< 0.75s) utterance matching Speaker 1 must NOT spawn a new speaker
    sid_short, _ = diarizer.assign(_tone(200.0, 0.5), timestamp_sec=5.0)
    assert sid_short == "remote_1"

    # Rename Remote 1 -> Alex; subsequent utterances for remote_1 inherit "Alex"
    diarizer.rename_speaker("remote_1", "Alex")
    sid1_again, lbl1_again = diarizer.assign(_tone(200.0, 1.5), timestamp_sec=7.0)
    assert (sid1_again, lbl1_again) == ("remote_1", "Alex")

    # Speaker 3 (600 Hz) -> creates remote_3 (hits max_speakers=3)
    sid3, lbl3 = diarizer.assign(_tone(600.0, 1.5), timestamp_sec=9.0)
    assert (sid3, lbl3) == ("remote_3", "Remote 3")

    # 4th distinct voice (900 Hz) cannot exceed max_speakers=3
    sid4, _ = diarizer.assign(_tone(900.0, 1.5), timestamp_sec=11.0)
    assert sid4 in {"remote_1", "remote_2", "remote_3"}


def test_offline_agglomerative_diarization(tmp_path: Path) -> None:
    # Build a 10-second remote.wav with 3 speakers interleaved + a short 0.5s clip
    clips = [
        ("seg1", 0.0, 2.0, _tone(200.0, 2.0)),   # Speaker A -> remote_1
        ("seg2", 2.0, 4.0, _tone(380.0, 2.0)),   # Speaker B -> remote_2
        ("seg3", 4.0, 6.0, _tone(200.0, 2.0)),   # Speaker A -> remote_1
        ("seg4", 6.0, 8.0, _tone(600.0, 2.0)),   # Speaker C -> remote_3
        ("seg5", 8.0, 8.5, _tone(380.0, 0.5)),   # Short Speaker B -> remote_2
        ("seg6", 8.5, 10.5, _tone(380.0, 2.0)),  # Speaker B -> remote_2
    ]
    full_audio = np.concatenate([c[3] for c in clips])
    wav_path = tmp_path / "remote.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(float32_to_int16_pcm(full_audio).tobytes())

    segments = [
        TranscriptSegment(
            id=cid,
            channel="remote",
            speaker="Remote",
            start_sec=start,
            end_sec=end,
            text=f"Line {cid}",
        )
        for cid, start, end, _ in clips
    ]

    out = diarize_offline_segments(
        wav_path,
        segments,
        _OrthogonalEmbedder(),
        base_label="Remote",
        similarity_threshold=0.60,
        max_speakers=8,
        custom_names={"remote_1": "Alice"},
    )
    by_id = {s.id: s for s in out}

    assert by_id["seg1"].speaker_id == "remote_1"
    assert by_id["seg1"].speaker == "Alice"
    assert by_id["seg2"].speaker_id == "remote_2"
    assert by_id["seg2"].speaker == "Remote 2"
    assert by_id["seg3"].speaker_id == "remote_1"
    assert by_id["seg4"].speaker_id == "remote_3"
    assert by_id["seg5"].speaker_id == "remote_2"
    assert by_id["seg6"].speaker_id == "remote_2"


def test_real_sherpa_onnx_speaker_embedder() -> None:
    model_path = ensure_speaker_model()
    assert model_path.is_file()

    embedder = SpeakerEmbedder(model_path=model_path)
    assert embedder.dim >= 128

    emb1 = embedder.extract(_tone(240.0, 2.0))
    emb2 = embedder.extract(_tone(520.0, 2.0))
    assert emb1 is not None and emb2 is not None
    assert emb1.shape == (embedder.dim,)
    assert np.all(np.isfinite(emb1))
    assert abs(float(np.linalg.norm(emb1)) - 1.0) < 1e-4
    assert abs(float(np.linalg.norm(emb2)) - 1.0) < 1e-4
