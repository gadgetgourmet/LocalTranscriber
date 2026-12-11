"""Speaker embedding extraction, online clustering, and offline agglomerative diarization."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from local_transcriber.audio.resample import TARGET_SAMPLE_RATE
from local_transcriber.models import TranscriptSegment

logger = logging.getLogger(__name__)

_MODEL_CANDIDATES: list[tuple[str, str]] = [
    (
        "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
    ),
    (
        "wespeaker_en_voxceleb_resnet34.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx",
    ),
]


class EmbedderProtocol(Protocol):
    """Protocol implemented by SpeakerEmbedder (and test doubles)."""

    def extract(self, audio_16k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray | None: ...


def default_model_cache_dirs() -> list[Path]:
    """Return candidate directories for caching downloaded ONNX speaker models."""
    dirs: list[Path] = []
    if sys.platform == "darwin":
        dirs.append(Path.home() / "Library" / "Application Support" / "LocalTranscriber" / "models")
    appdata = os.environ.get("APPDATA")
    if appdata:
        dirs.append(Path(appdata) / "LocalTranscriber" / "models")
        dirs.append(Path(appdata) / "LocalTranscribe" / "models")
    dirs.append(Path.home() / ".local_transcriber" / "models")
    dirs.append(Path(tempfile.gettempdir()) / "LocalTranscriber" / "models")
    return dirs


def ensure_speaker_model(model_dir: Path | None = None) -> Path:
    """Return path to cached WeSpeaker ONNX model, downloading it atomically if needed."""
    candidate_dirs = [Path(model_dir)] if model_dir is not None else default_model_cache_dirs()

    # 1. Check if already cached in any candidate directory.
    for d in candidate_dirs:
        for filename, _ in _MODEL_CANDIDATES:
            existing = d / filename
            try:
                if existing.is_file() and existing.stat().st_size > 1_000_000:
                    return existing
            except OSError:
                continue

    # 2. Pick first writable cache directory and download.
    target_dir: Path | None = None
    for d in candidate_dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            target_dir = d
            break
        except OSError:
            continue

    if target_dir is None:
        raise RuntimeError("No writable directory available for speaker diarization model cache.")

    last_err: Exception | None = None
    for filename, url in _MODEL_CANDIDATES:
        dest = target_dir / filename
        tmp = target_dir / f"{filename}.tmp"
        try:
            logger.info("Downloading speaker diarization model %s...", filename)
            req = urllib.request.Request(url, headers={"User-Agent": "LocalTranscriber/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 128)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp.stat().st_size <= 1_000_000:
                raise RuntimeError(f"Downloaded file {filename} is unexpectedly small.")
            tmp.replace(dest)
            logger.info("Saved speaker model to %s", dest)
            return dest
        except Exception as exc:
            last_err = exc
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    raise RuntimeError(f"Failed to download speaker diarization model: {last_err}")


class SpeakerEmbedder:
    """Thread-safe sherpa-onnx speaker embedding extractor (CPU)."""

    def __init__(self, model_path: Path | None = None, num_threads: int = 2) -> None:
        import sherpa_onnx

        resolved = Path(model_path) if model_path is not None else ensure_speaker_model()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(resolved),
            num_threads=num_threads,
            debug=False,
            provider="cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self._dim = int(self._extractor.dim)
        self._lock = threading.Lock()
        self.model_path = resolved

    @property
    def dim(self) -> int:
        return self._dim

    def extract(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray | None:
        """Compute L2-normalized speaker embedding vector for 16 kHz mono float32 audio."""
        samples = np.ascontiguousarray(audio_16k, dtype=np.float32).reshape(-1)
        if samples.size < int(0.3 * sample_rate):
            return None

        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(int(sample_rate), samples)
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                return None
            emb = np.asarray(self._extractor.compute(stream), dtype=np.float32).reshape(-1)

        norm = float(np.linalg.norm(emb))
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        return emb / norm


@dataclass(slots=True)
class _SpeakerCluster:
    speaker_id: str
    centroid: np.ndarray
    count: int
    last_seen_sec: float


class OnlineSpeakerDiarizer:
    """Online cosine-similarity speaker clustering for live remote audio."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        *,
        base_label: str = "Remote",
        similarity_threshold: float = 0.55,
        max_speakers: int = 8,
        min_embed_sec: float = 0.75,
        min_centroid_update_sec: float = 1.2,
    ) -> None:
        self._embedder = embedder
        self.base_label = base_label
        self.similarity_threshold = float(similarity_threshold)
        self.max_speakers = max(1, int(max_speakers))
        self.min_embed_sec = float(min_embed_sec)
        self.min_centroid_update_sec = float(min_centroid_update_sec)

        self._clusters: list[_SpeakerCluster] = []
        self._custom_names: dict[str, str] = {}
        self._last_cluster: _SpeakerCluster | None = None

    def reset(
        self,
        *,
        base_label: str | None = None,
        similarity_threshold: float | None = None,
        max_speakers: int | None = None,
    ) -> None:
        if base_label is not None:
            self.base_label = base_label
        if similarity_threshold is not None:
            self.similarity_threshold = float(similarity_threshold)
        if max_speakers is not None:
            self.max_speakers = max(1, int(max_speakers))
        self._clusters.clear()
        self._custom_names.clear()
        self._last_cluster = None

    def rename_speaker(self, speaker_id: str, new_name: str) -> None:
        cleaned = new_name.strip()
        if cleaned:
            self._custom_names[speaker_id] = cleaned

    def get_label(self, speaker_id: str) -> str:
        if speaker_id in self._custom_names:
            return self._custom_names[speaker_id]
        if speaker_id.startswith("remote_"):
            suffix = speaker_id.split("_", 1)[1]
            return f"{self.base_label} {suffix}"
        return self.base_label

    def _recent_fallback(self, timestamp_sec: float) -> tuple[str, str]:
        if self._last_cluster is not None and (timestamp_sec - self._last_cluster.last_seen_sec) <= 6.0:
            return self._last_cluster.speaker_id, self.get_label(self._last_cluster.speaker_id)
        return "remote", self.base_label

    def _best_match(self, emb: np.ndarray) -> tuple[_SpeakerCluster | None, float]:
        best_cluster: _SpeakerCluster | None = None
        best_sim = -1.0
        for cluster in self._clusters:
            sim = float(np.dot(emb, cluster.centroid))
            if sim > best_sim:
                best_sim = sim
                best_cluster = cluster
        return best_cluster, best_sim

    def assign(
        self,
        audio_16k: np.ndarray,
        timestamp_sec: float,
        *,
        is_interim: bool = False,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> tuple[str, str]:
        """Assign `(speaker_id, display_label)` to a remote utterance."""
        dur_sec = float(audio_16k.size) / float(sample_rate)

        # Short utterances (< min_embed_sec) never spawn a new speaker cluster.
        if dur_sec < self.min_embed_sec:
            if self._clusters:
                emb = self._embedder.extract(audio_16k, sample_rate=sample_rate)
                if emb is not None:
                    best, sim = self._best_match(emb)
                    if best is not None and sim >= (self.similarity_threshold - 0.10):
                        if not is_interim:
                            best.last_seen_sec = max(best.last_seen_sec, timestamp_sec)
                            self._last_cluster = best
                        return best.speaker_id, self.get_label(best.speaker_id)
            return self._recent_fallback(timestamp_sec)

        emb = self._embedder.extract(audio_16k, sample_rate=sample_rate)
        if emb is None:
            return self._recent_fallback(timestamp_sec)

        best, best_sim = self._best_match(emb)

        if is_interim:
            # Read-only lookup: never mutate centroids or create clusters on interim captions.
            if best is not None and best_sim >= (self.similarity_threshold - 0.05):
                return best.speaker_id, self.get_label(best.speaker_id)
            return self._recent_fallback(timestamp_sec)

        if best is not None and best_sim >= self.similarity_threshold:
            if dur_sec >= self.min_centroid_update_sec:
                updated = (best.centroid * float(best.count)) + emb
                norm = float(np.linalg.norm(updated))
                if norm > 1e-6:
                    best.centroid = updated / norm
                best.count += 1
            best.last_seen_sec = max(best.last_seen_sec, timestamp_sec)
            self._last_cluster = best
            return best.speaker_id, self.get_label(best.speaker_id)

        if len(self._clusters) < self.max_speakers:
            spk_id = f"remote_{len(self._clusters) + 1}"
            cluster = _SpeakerCluster(
                speaker_id=spk_id,
                centroid=emb.copy(),
                count=1,
                last_seen_sec=timestamp_sec,
            )
            self._clusters.append(cluster)
            self._last_cluster = cluster
            return spk_id, self.get_label(spk_id)

        # Max speaker cap reached: assign to closest existing cluster.
        assert best is not None
        best.last_seen_sec = max(best.last_seen_sec, timestamp_sec)
        self._last_cluster = best
        return best.speaker_id, self.get_label(best.speaker_id)


def _read_mono_wav_float32(wav_path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = int(wf.getframerate())
        channels = int(wf.getnchannels())
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (pcm.size // channels) * channels
        pcm = pcm[:usable].reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return sr, pcm


def diarize_offline_segments(
    wav_path: Path,
    segments: list[TranscriptSegment],
    embedder: EmbedderProtocol,
    *,
    base_label: str = "Remote",
    similarity_threshold: float = 0.55,
    max_speakers: int = 8,
    min_embed_sec: float = 0.75,
    custom_names: dict[str, str] | None = None,
) -> list[TranscriptSegment]:
    """Perform global agglomerative clustering across saved remote WAV segments."""
    if not segments or not wav_path.is_file():
        return segments

    sr, audio = _read_mono_wav_float32(wav_path)
    if audio.size == 0:
        return segments

    remote_indices = [i for i, s in enumerate(segments) if s.channel == "remote"]
    if not remote_indices:
        return segments

    # Sort remote indices chronologically so speaker_1 is always first speaker chronologically.
    remote_indices.sort(key=lambda idx: (segments[idx].start_sec, segments[idx].end_sec))

    valid_indices: list[int] = []
    valid_embs: list[np.ndarray] = []
    short_indices: list[int] = []

    for idx in remote_indices:
        seg = segments[idx]
        s_sample = max(0, int(round(seg.start_sec * sr)))
        e_sample = min(audio.size, int(round(seg.end_sec * sr)))
        clip = audio[s_sample:e_sample]
        if (clip.size / float(sr)) >= min_embed_sec:
            emb = embedder.extract(clip, sample_rate=sr)
            if emb is not None:
                valid_indices.append(idx)
                valid_embs.append(emb)
                continue
        short_indices.append(idx)

    names = custom_names or {}

    if not valid_indices:
        for idx in remote_indices:
            segments[idx].speaker_id = "remote_1"
            segments[idx].speaker = names.get("remote_1", f"{base_label} 1")
        return segments

    if len(valid_indices) == 1:
        raw_labels = np.array([1], dtype=np.int32)
    else:
        emb_matrix = np.vstack(valid_embs)
        # Guard against zero-distance / identical rows before cosine linkage.
        Z = linkage(emb_matrix, method="average", metric="cosine")
        dist_thresh = max(0.05, min(1.5, 1.0 - float(similarity_threshold)))
        raw_labels = fcluster(Z, t=dist_thresh, criterion="distance")
        unique_count = len(set(int(x) for x in raw_labels))
        if unique_count > max_speakers:
            raw_labels = fcluster(Z, t=max(1, int(max_speakers)), criterion="maxclust")

    # Remap labels in order of first chronological appearance -> remote_1, remote_2, ...
    remap: dict[int, str] = {}
    centroids: dict[str, list[np.ndarray]] = {}
    for pos, idx in enumerate(valid_indices):
        raw_lbl = int(raw_labels[pos])
        if raw_lbl not in remap:
            remap[raw_lbl] = f"remote_{len(remap) + 1}"
            centroids[remap[raw_lbl]] = []
        spk_id = remap[raw_lbl]
        centroids[spk_id].append(valid_embs[pos])
        segments[idx].speaker_id = spk_id
        segments[idx].speaker = names.get(spk_id, f"{base_label} {spk_id.split('_', 1)[1]}")

    # Compute L2-normalized cluster centroids for assigning short segments.
    cluster_centroids: dict[str, np.ndarray] = {}
    for spk_id, vecs in centroids.items():
        mean_vec = np.mean(np.vstack(vecs), axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-6:
            cluster_centroids[spk_id] = mean_vec / norm

    for idx in short_indices:
        seg = segments[idx]
        s_sample = max(0, int(round(seg.start_sec * sr)))
        e_sample = min(audio.size, int(round(seg.end_sec * sr)))
        clip = audio[s_sample:e_sample]

        assigned_id = ""
        emb = embedder.extract(clip, sample_rate=sr) if clip.size > 0 else None
        if emb is not None and cluster_centroids:
            best_id = ""
            best_sim = -1.0
            for spk_id, cent in cluster_centroids.items():
                sim = float(np.dot(emb, cent))
                if sim > best_sim:
                    best_sim = sim
                    best_id = spk_id
            if best_id and best_sim >= (similarity_threshold - 0.12):
                assigned_id = best_id

        if not assigned_id:
            # Fall back to nearest-in-time clustered remote segment.
            mid = 0.5 * (seg.start_sec + seg.end_sec)
            nearest_idx = min(
                valid_indices,
                key=lambda v_idx: abs(0.5 * (segments[v_idx].start_sec + segments[v_idx].end_sec) - mid),
            )
            assigned_id = segments[nearest_idx].speaker_id

        seg.speaker_id = assigned_id
        seg.speaker = names.get(assigned_id, f"{base_label} {assigned_id.split('_', 1)[1]}")

    return segments
