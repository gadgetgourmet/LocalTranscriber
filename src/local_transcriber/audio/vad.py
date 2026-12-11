"""Streaming Silero VAD speech detector and per-channel UtteranceSegmenter."""

from __future__ import annotations

import logging
import threading
import uuid
from collections import deque

import numpy as np

from local_transcriber.audio.resample import TARGET_SAMPLE_RATE, compute_rms_db
from local_transcriber.models import ChannelType, Utterance

logger = logging.getLogger(__name__)

FRAME_SAMPLES = 512      # 32 ms at 16 kHz (Silero v5 window)
CONTEXT_SAMPLES = 64     # 4 ms left context required by Silero v5


class SileroSpeechDetector:
    """Streaming Silero VAD wrapper maintaining persistent LSTM state per stream.

    Falls back gracefully to an adaptive RMS energy detector if ONNX Silero fails to load.
    """

    _SHARED_MODEL = None
    _MODEL_LOAD_LOCK = threading.Lock()
    _INFERENCE_LOCK = threading.Lock()

    def __init__(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._model = self._load_shared_model()

    @classmethod
    def _load_shared_model(cls):
        if cls._SHARED_MODEL is not None:
            return cls._SHARED_MODEL
        with cls._MODEL_LOAD_LOCK:
            if cls._SHARED_MODEL is not None:
                return cls._SHARED_MODEL
            try:
                from faster_whisper.vad import get_vad_model

                cls._SHARED_MODEL = get_vad_model()
            except Exception as exc:
                logger.warning("Silero VAD unavailable, falling back to energy VAD: %s", exc)
                cls._SHARED_MODEL = False
        return cls._SHARED_MODEL

    def reset_states(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)

    def speech_prob(self, frame_512: np.ndarray) -> float:
        """Compute speech probability in [0.0, 1.0] for a 512-sample float32 16 kHz frame."""
        frame = np.asarray(frame_512, dtype=np.float32)
        if frame.size != FRAME_SAMPLES:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            copy_n = min(FRAME_SAMPLES, frame.size)
            padded[:copy_n] = frame[:copy_n]
            frame = padded

        # Fast-path near-digital-zero silence (avoids unnecessary ONNX calls on watchdog zeros).
        if float(np.max(np.abs(frame))) < 1e-5:
            # Decay hidden state gently during silence without corrupting speech onset.
            return 0.0

        if self._model and getattr(self._model, "session", None) is not None:
            try:
                window = np.concatenate([self._context, frame])[None, :]
                with self._INFERENCE_LOCK:
                    out, nh, nc = self._model.session.run(
                        None,
                        {"input": window, "h": self._h, "c": self._c},
                    )
                self._h = nh
                self._c = nc
                self._context = frame[-CONTEXT_SAMPLES:].copy()
                return float(out.reshape(-1)[0])
            except Exception as exc:
                logger.warning("Silero VAD inference failed, using RMS fallback: %s", exc)
                self._model = False

        # Fallback: map RMS dB in [-55 dB, -25 dB] to [0.0, 1.0]
        db = compute_rms_db(frame)
        return max(0.0, min(1.0, (db + 55.0) / 30.0))


class UtteranceSegmenter:
    """Segments a continuous 16 kHz mono float32 stream into speech Utterances."""

    def __init__(
        self,
        channel: ChannelType,
        speaker: str,
        vad_threshold: float = 0.55,
        noise_gate_db: float = -45.0,
        silence_duration_ms: int = 700,
        min_speech_ms: int = 300,
        max_segment_sec: float = 15.0,
        pre_roll_sec: float = 0.35,
        interim_captions: bool = True,
        detector: SileroSpeechDetector | None = None,
    ) -> None:
        self.channel: ChannelType = channel
        self.speaker = speaker
        self.vad_threshold = float(vad_threshold)
        self.noise_gate_db = float(noise_gate_db)
        self.silence_duration_ms = int(silence_duration_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.max_segment_sec = float(max_segment_sec)
        self.interim_captions = bool(interim_captions)

        self._detector = detector or SileroSpeechDetector()

        self._pre_roll_max_frames = max(1, int(round(pre_roll_sec * TARGET_SAMPLE_RATE / FRAME_SAMPLES)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_max_frames)
        self._pending = np.empty(0, dtype=np.float32)
        self._total_samples_seen = 0

        self._speaking = False
        self._speech_frames: list[np.ndarray] = []
        self._speech_samples = 0
        self._active_speech_samples = 0
        self._silence_samples = 0
        self._onset_streak = 0
        self._utterance_start_sec = 0.0
        self._utterance_id = ""
        self._last_interim_at_samples = 0

        self._silence_flush_samples = int(round(self.silence_duration_ms * TARGET_SAMPLE_RATE / 1000.0))
        self._min_speech_samples = int(round(self.min_speech_ms * TARGET_SAMPLE_RATE / 1000.0))
        self._max_segment_samples = int(round(self.max_segment_sec * TARGET_SAMPLE_RATE))
        self._keep_trailing_silence_samples = int(round(0.15 * TARGET_SAMPLE_RATE))

    def update_settings(
        self,
        *,
        speaker: str | None = None,
        vad_threshold: float | None = None,
        noise_gate_db: float | None = None,
        silence_duration_ms: int | None = None,
        min_speech_ms: int | None = None,
        max_segment_sec: float | None = None,
        interim_captions: bool | None = None,
    ) -> None:
        if speaker is not None:
            self.speaker = speaker
        if vad_threshold is not None:
            self.vad_threshold = float(vad_threshold)
        if noise_gate_db is not None:
            self.noise_gate_db = float(noise_gate_db)
        if silence_duration_ms is not None:
            self.silence_duration_ms = int(silence_duration_ms)
            self._silence_flush_samples = int(
                round(self.silence_duration_ms * TARGET_SAMPLE_RATE / 1000.0)
            )
        if min_speech_ms is not None:
            self.min_speech_ms = int(min_speech_ms)
            self._min_speech_samples = int(round(self.min_speech_ms * TARGET_SAMPLE_RATE / 1000.0))
        if max_segment_sec is not None:
            self.max_segment_sec = float(max_segment_sec)
            self._max_segment_samples = int(round(self.max_segment_sec * TARGET_SAMPLE_RATE))
        if interim_captions is not None:
            self.interim_captions = bool(interim_captions)

    def feed(self, samples: np.ndarray, suppress_trigger: bool = False) -> list[Utterance]:
        """Feed 16 kHz mono float32 samples; returns zero or more interim/final Utterances."""
        if samples.size == 0:
            return []

        chunk = np.asarray(samples, dtype=np.float32)
        if self._pending.size > 0:
            buf = np.concatenate([self._pending, chunk])
        else:
            buf = chunk

        emitted: list[Utterance] = []
        offset = 0
        total = buf.size

        while offset + FRAME_SAMPLES <= total:
            frame = buf[offset : offset + FRAME_SAMPLES].copy()
            frame_end_sample = self._total_samples_seen + FRAME_SAMPLES
            self._total_samples_seen = frame_end_sample
            offset += FRAME_SAMPLES

            frame_db = compute_rms_db(frame)
            prob = self._detector.speech_prob(frame)
            if suppress_trigger and not self._speaking:
                is_speech = False
            else:
                is_speech = (frame_db >= self.noise_gate_db) and (prob >= self.vad_threshold)
            utts = self._process_frame(frame, is_speech, frame_end_sample)
            if utts:
                emitted.extend(utts)

        self._pending = buf[offset:].copy()
        return emitted

    def _process_frame(
        self, frame: np.ndarray, is_speech: bool, frame_end_sample: int
    ) -> list[Utterance]:
        emitted: list[Utterance] = []

        if not self._speaking:
            self._pre_roll.append(frame)
            if is_speech:
                self._onset_streak += 1
                if self._onset_streak >= 3:
                    # Enter SPEAKING state, including pre-roll so word onsets are preserved.
                    self._speaking = True
                    self._utterance_id = uuid.uuid4().hex[:12]
                    pre_frames = list(self._pre_roll)
                    self._pre_roll.clear()
                    self._speech_frames = pre_frames
                    self._speech_samples = len(pre_frames) * FRAME_SAMPLES
                    self._active_speech_samples = self._onset_streak * FRAME_SAMPLES
                    self._silence_samples = 0
                    self._last_interim_at_samples = 0
                    self._utterance_start_sec = max(
                        0.0, (frame_end_sample - self._speech_samples) / float(TARGET_SAMPLE_RATE)
                    )
            else:
                self._onset_streak = 0
            return emitted

        # Currently SPEAKING
        self._speech_frames.append(frame)
        self._speech_samples += FRAME_SAMPLES

        if is_speech:
            self._silence_samples = 0
            self._active_speech_samples += FRAME_SAMPLES
        else:
            self._silence_samples += FRAME_SAMPLES

        # 1. Check silence flush
        if self._silence_samples >= self._silence_flush_samples:
            utt = self._finalize_current(trim_excess_silence=True)
            if utt is not None:
                emitted.append(utt)
            return emitted

        # 2. Check max segment duration split
        if self._speech_samples >= self._max_segment_samples:
            utt = self._split_at_low_energy()
            if utt is not None:
                emitted.append(utt)
            return emitted

        # 3. Emit interim caption update every ~1.5s after 2.0s of active speech
        if (
            self.interim_captions
            and self._speech_samples >= 2 * TARGET_SAMPLE_RATE
            and (self._speech_samples - self._last_interim_at_samples) >= int(1.5 * TARGET_SAMPLE_RATE)
        ):
            self._last_interim_at_samples = self._speech_samples
            audio = np.concatenate(self._speech_frames)
            emitted.append(
                Utterance(
                    channel=self.channel,
                    speaker=self.speaker,
                    start_sec=self._utterance_start_sec,
                    end_sec=self._utterance_start_sec + (audio.size / float(TARGET_SAMPLE_RATE)),
                    audio=audio,
                    is_interim=True,
                    utterance_id=self._utterance_id,
                )
            )

        return emitted

    def _finalize_current(self, trim_excess_silence: bool) -> Utterance | None:
        audio = np.concatenate(self._speech_frames) if self._speech_frames else np.empty(0, dtype=np.float32)

        if trim_excess_silence and self._silence_samples > self._keep_trailing_silence_samples:
            drop = self._silence_samples - self._keep_trailing_silence_samples
            if drop < audio.size:
                audio = audio[: audio.size - drop]

        utt_id = self._utterance_id
        start_sec = self._utterance_start_sec
        active_speech = self._active_speech_samples

        self._reset_speaking_state()

        if audio.size == 0 or active_speech < self._min_speech_samples:
            return None
        if compute_rms_db(audio) < self.noise_gate_db:
            return None

        return Utterance(
            channel=self.channel,
            speaker=self.speaker,
            start_sec=start_sec,
            end_sec=start_sec + (audio.size / float(TARGET_SAMPLE_RATE)),
            audio=audio,
            is_interim=False,
            utterance_id=utt_id,
        )

    def _split_at_low_energy(self) -> Utterance | None:
        """Split a long utterance at the quietest 100 ms window within its last 2 seconds."""
        audio = np.concatenate(self._speech_frames)
        win = int(0.1 * TARGET_SAMPLE_RATE)  # 100 ms = 1600 samples
        search_tail = min(audio.size - win, 2 * TARGET_SAMPLE_RATE)

        split_idx = audio.size
        if search_tail > win:
            tail_start = audio.size - search_tail
            best_energy = float("inf")
            best_idx = audio.size
            step = FRAME_SAMPLES
            for pos in range(tail_start, audio.size - win + 1, step):
                energy = float(np.mean(np.square(audio[pos : pos + win], dtype=np.float32)))
                if energy < best_energy:
                    best_energy = energy
                    best_idx = pos + (win // 2)
            split_idx = best_idx

        head_audio = audio[:split_idx].copy()
        tail_audio = audio[split_idx:].copy()

        utt_id = self._utterance_id
        start_sec = self._utterance_start_sec
        head_dur = head_audio.size / float(TARGET_SAMPLE_RATE)

        # Carry tail into a fresh speaking utterance so no words are lost across splits.
        if tail_audio.size >= FRAME_SAMPLES:
            self._utterance_id = uuid.uuid4().hex[:12]
            self._utterance_start_sec = start_sec + head_dur
            self._speech_frames = [tail_audio]
            self._speech_samples = tail_audio.size
            self._active_speech_samples = tail_audio.size
            self._silence_samples = 0
            self._last_interim_at_samples = 0
        else:
            self._reset_speaking_state()

        if head_audio.size < self._min_speech_samples:
            return None

        return Utterance(
            channel=self.channel,
            speaker=self.speaker,
            start_sec=start_sec,
            end_sec=start_sec + head_dur,
            audio=head_audio,
            is_interim=False,
            utterance_id=utt_id,
        )

    def _reset_speaking_state(self) -> None:
        self._speaking = False
        self._speech_frames = []
        self._speech_samples = 0
        self._active_speech_samples = 0
        self._silence_samples = 0
        self._onset_streak = 0
        self._utterance_id = ""
        self._last_interim_at_samples = 0

    def flush(self) -> Utterance | None:
        """Force-emit any active utterance when recording stops."""
        if not self._speaking:
            return None
        return self._finalize_current(trim_excess_silence=False)
