"""Whisper transcription engine supporting faster-whisper (CUDA/CPU) and mlx-whisper (Apple Silicon Metal)."""

from __future__ import annotations

import logging
import uuid
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from local_transcriber.audio.resample import compute_rms_db
from local_transcriber.cuda_setup import configure_cuda_dlls, get_gpu_info
from local_transcriber.models import ChannelType, TranscriptSegment, Utterance

configure_cuda_dlls()

logger = logging.getLogger(__name__)

MLX_MODEL_REPOS: dict[str, str] = {
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "distil-large-v3": "mlx-community/distil-whisper-large-v3",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "tiny": "mlx-community/whisper-tiny-mlx",
}

_ALWAYS_ARTIFACT_PHRASES = {
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "mbc 뉴스",
    "시청해주셔서 감사합니다",
    "ご視聴ありがとうございました",
    "sous-titres réalisés",
    "amara.org",
}

_SHORT_NOISE_PHRASES = {
    "thank you",
    "thank you very much",
    "thanks",
    "bye",
    "bye bye",
    "bye-bye",
    "goodbye",
    "see you",
    "you",
    "okay",
    "hmm",
    "uh",
    "um",
}


def _is_hallucination(
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    audio_rms_db: float | None = None,
) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    # Pure punctuation or musical/non-speech symbols
    if all(ch in ".,!?…-_—~♪♫*[]() " for ch in cleaned):
        return True
    # High standalone no-speech probability, or moderate no-speech with weak token confidence
    if no_speech_prob > 0.60:
        return True
    if no_speech_prob > 0.45 and avg_logprob < -0.65:
        return True

    lowered = cleaned.lower().strip(" .,!?\"'~…")
    if lowered in _ALWAYS_ARTIFACT_PHRASES:
        if (
            no_speech_prob > 0.15
            or avg_logprob < -0.50
            or (audio_rms_db is not None and audio_rms_db < -35.0)
        ):
            return True
    if lowered in _SHORT_NOISE_PHRASES:
        if (
            no_speech_prob > 0.25
            or avg_logprob < -0.55
            or (audio_rms_db is not None and audio_rms_db < -38.0)
        ):
            return True
    return False


class WhisperEngine:
    """Thread-confined Whisper engine supporting faster-whisper (CUDA/CPU) and mlx-whisper (Apple Silicon)."""

    def __init__(self) -> None:
        self._model: Any = None
        self._backend: str = "faster_whisper"
        self._mlx_repo: str = ""
        self.model_name: str = ""
        self.active_device: str = "cpu"
        self.active_compute_type: str = "int8"
        self.gpu_info: dict = {}

    @property
    def is_loaded(self) -> bool:
        if self._backend == "mlx":
            return bool(self._mlx_repo)
        return self._model is not None

    def _load_mlx(self, model_name: str) -> None:
        import mlx.core as mx
        import mlx_whisper

        repo = MLX_MODEL_REPOS.get(model_name, model_name)
        # Pre-fetch / warm model weights so first live utterance has low latency.
        try:
            from mlx_whisper.load_models import load_model

            load_model(repo, dtype=mx.float16)
        except Exception:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo)
            _ = mlx_whisper  # ensure module imported cleanly

        self._backend = "mlx"
        self._mlx_repo = repo
        self._model = None
        self.model_name = model_name
        self.active_device = "mlx"
        self.active_compute_type = "float16"

    def _load_faster_whisper(
        self,
        model_name: str,
        requested_device: str,
        compute_type: str,
    ) -> str:
        from faster_whisper import WhisperModel

        fallback_reason = ""
        try:
            self._model = WhisperModel(
                model_name,
                device=requested_device,
                compute_type=compute_type,
            )
            self._backend = "faster_whisper"
            self._mlx_repo = ""
            self.model_name = model_name
            self.active_device = requested_device
            self.active_compute_type = compute_type
        except Exception as exc:
            if requested_device != "cpu":
                logger.warning(
                    "Accelerator Whisper load failed (%s); falling back to CPU int8.", exc
                )
                fallback_reason = str(exc)
                self._model = WhisperModel(model_name, device="cpu", compute_type="int8")
                self._backend = "faster_whisper"
                self._mlx_repo = ""
                self.model_name = model_name
                self.active_device = "cpu"
                self.active_compute_type = "int8"
            else:
                raise
        return fallback_reason

    def load(
        self,
        model_name: str,
        device: str = "cuda",
        compute_type: str = "float16",
    ) -> dict:
        """Load or switch Whisper using MLX (Apple Silicon), CUDA (Windows), or CPU fallback."""
        configure_cuda_dlls()
        self.gpu_info = get_gpu_info()

        requested_device = device
        if requested_device in ("cuda", "mlx") and self.gpu_info.get("mlx_available", False):
            requested_device = "mlx"
        elif requested_device == "mlx" and not self.gpu_info.get("mlx_available", False):
            requested_device = "cuda" if self.gpu_info.get("cuda_available", False) else "cpu"
            if requested_device == "cpu":
                compute_type = "int8"
        elif requested_device == "cuda" and not self.gpu_info.get("cuda_available", False):
            logger.warning("CUDA device not detected; falling back to CPU int8.")
            requested_device = "cpu"
            compute_type = "int8"

        fallback_reason = ""
        if requested_device == "mlx":
            try:
                self._load_mlx(model_name)
            except Exception as exc:
                logger.warning("MLX Whisper load failed (%s); falling back to CPU int8.", exc)
                fallback_reason = str(exc)
                extra_fb = self._load_faster_whisper(model_name, "cpu", "int8")
                if extra_fb:
                    fallback_reason = extra_fb
        else:
            fallback_reason = self._load_faster_whisper(model_name, requested_device, compute_type)

        return {
            "model_name": self.model_name,
            "device": self.active_device,
            "compute_type": self.active_compute_type,
            "gpu_name": self.gpu_info.get("gpu_name", ""),
            "vram_mb": self.gpu_info.get("vram_mb"),
            "fallback_reason": fallback_reason,
        }

    def transcribe_utterance(
        self,
        utterance: Utterance,
        language: str | None = None,
    ) -> TranscriptSegment | None:
        """Transcribe a segmented utterance (interim or final)."""
        if not self.is_loaded:
            raise RuntimeError("Whisper model is not loaded.")

        audio = np.asarray(utterance.audio, dtype=np.float32)
        if audio.size < 1600:  # < 100 ms
            return None

        audio_rms_db = compute_rms_db(audio)
        if audio_rms_db < -50.0:
            return None

        texts: list[str] = []
        logprobs: list[float] = []
        no_speech_probs: list[float] = []

        if self._backend == "mlx":
            import mlx_whisper

            result = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self._mlx_repo,
                language=language,
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                logprob_threshold=-0.8,
                compression_ratio_threshold=2.4,
                verbose=False,
            )
            segs = result.get("segments") or []
            for seg in segs:
                txt = str(seg.get("text", "")).strip()
                if txt:
                    texts.append(txt)
                    logprobs.append(float(seg.get("avg_logprob", 0.0)))
                    no_speech_probs.append(float(seg.get("no_speech_prob", 0.0)))
            if not texts and str(result.get("text", "")).strip():
                texts.append(str(result["text"]).strip())
        else:
            beam = 1 if utterance.is_interim else 5
            transcribe_kwargs: dict = {
                "language": language,
                "beam_size": beam,
                "vad_filter": not utterance.is_interim,
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.55,
                "log_prob_threshold": -0.8,
                "compression_ratio_threshold": 2.4,
                "without_timestamps": utterance.is_interim,
            }
            if not utterance.is_interim:
                transcribe_kwargs["vad_parameters"] = {
                    "threshold": 0.55,
                    "min_speech_duration_ms": 250,
                    "min_silence_duration_ms": 500,
                }
                transcribe_kwargs["hallucination_silence_threshold"] = 1.5

            segments_iter, _info = self._model.transcribe(audio, **transcribe_kwargs)
            for seg in segments_iter:
                txt = seg.text.strip()
                if txt:
                    texts.append(txt)
                    logprobs.append(float(getattr(seg, "avg_logprob", 0.0)))
                    no_speech_probs.append(float(getattr(seg, "no_speech_prob", 0.0)))

        joined = " ".join(texts).strip()
        if not joined:
            return None

        avg_lp = sum(logprobs) / len(logprobs) if logprobs else 0.0
        avg_nsp = sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else 0.0

        if _is_hallucination(joined, avg_lp, avg_nsp, audio_rms_db=audio_rms_db):
            return None

        return TranscriptSegment(
            id=utterance.utterance_id or uuid.uuid4().hex[:12],
            channel=utterance.channel,
            speaker=utterance.speaker,
            start_sec=utterance.start_sec,
            end_sec=utterance.end_sec,
            text=joined,
            avg_logprob=avg_lp,
            no_speech_prob=avg_nsp,
        )

    @staticmethod
    def _wav_duration_sec(wav_path: Path) -> float:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = max(1, int(wf.getframerate()))
                return max(0.01, float(wf.getnframes()) / float(sr))
        except Exception:
            return 0.01

    def transcribe_file(
        self,
        wav_path: Path,
        channel: ChannelType,
        speaker: str,
        language: str | None = None,
        progress_cb: Callable[[int], None] | None = None,
    ) -> list[TranscriptSegment]:
        """Full-file high-accuracy Whisper pass for post-meeting polishing."""
        if not self.is_loaded:
            raise RuntimeError("Whisper model is not loaded.")
        if not wav_path.is_file():
            return []

        results: list[TranscriptSegment] = []

        if self._backend == "mlx":
            import mlx_whisper

            duration = self._wav_duration_sec(wav_path)
            result = mlx_whisper.transcribe(
                str(wav_path),
                path_or_hf_repo=self._mlx_repo,
                language=language,
                condition_on_previous_text=True,
                no_speech_threshold=0.55,
                logprob_threshold=-0.8,
                compression_ratio_threshold=2.4,
                verbose=False,
            )
            for seg in result.get("segments") or []:
                txt = str(seg.get("text", "")).strip()
                avg_lp = float(seg.get("avg_logprob", 0.0))
                avg_nsp = float(seg.get("no_speech_prob", 0.0))
                start_s = float(seg.get("start", 0.0))
                end_s = float(seg.get("end", start_s))
                if txt and not _is_hallucination(txt, avg_lp, avg_nsp):
                    results.append(
                        TranscriptSegment(
                            id=uuid.uuid4().hex[:12],
                            channel=channel,
                            speaker=speaker,
                            start_sec=start_s,
                            end_sec=end_s,
                            text=txt,
                            avg_logprob=avg_lp,
                            no_speech_prob=avg_nsp,
                        )
                    )
                if progress_cb is not None:
                    pct = max(0, min(100, int((end_s / duration) * 100)))
                    progress_cb(pct)
            if progress_cb is not None:
                progress_cb(100)
            return results

        segments_iter, info = self._model.transcribe(
            str(wav_path),
            language=language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.55,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 500,
            },
            condition_on_previous_text=True,
            hallucination_silence_threshold=1.5,
            no_speech_threshold=0.55,
            log_prob_threshold=-0.8,
            compression_ratio_threshold=2.4,
        )

        duration = max(0.01, float(getattr(info, "duration", 0.0) or 0.01))
        for seg in segments_iter:
            txt = seg.text.strip()
            avg_lp = float(getattr(seg, "avg_logprob", 0.0))
            avg_nsp = float(getattr(seg, "no_speech_prob", 0.0))
            if txt and not _is_hallucination(txt, avg_lp, avg_nsp):
                results.append(
                    TranscriptSegment(
                        id=uuid.uuid4().hex[:12],
                        channel=channel,
                        speaker=speaker,
                        start_sec=float(seg.start),
                        end_sec=float(seg.end),
                        text=txt,
                        avg_logprob=avg_lp,
                        no_speech_prob=avg_nsp,
                    )
                )
            if progress_cb is not None:
                pct = max(0, min(100, int((float(seg.end) / duration) * 100)))
                progress_cb(pct)

        if progress_cb is not None:
            progress_cb(100)
        return results
