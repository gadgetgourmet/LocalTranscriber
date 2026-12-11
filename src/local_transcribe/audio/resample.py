"""PCM conversion, multichannel downmixing, 16 kHz resampling, and dB metering."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


def pcm_bytes_to_mono_16k(
    data: bytes,
    sample_rate: int,
    channels: int,
    sample_format: str = "float32",
) -> np.ndarray:
    """Convert raw PCM bytes (float32 or int16, 1..N channels) to mono float32 at 16 kHz."""
    if not data:
        return np.empty(0, dtype=np.float32)

    if sample_format == "float32":
        samples = np.frombuffer(data, dtype=np.float32)
    elif sample_format == "int16":
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise ValueError(f"Unsupported sample_format: {sample_format}")

    if samples.size == 0:
        return np.empty(0, dtype=np.float32)

    channels = max(1, int(channels))
    if channels > 1:
        usable = (samples.size // channels) * channels
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        frames = samples[:usable].reshape(-1, channels)
        mono = frames.mean(axis=1, dtype=np.float32)
    else:
        mono = samples.astype(np.float32, copy=False)

    # Guard against NaN/Inf from rogue audio drivers.
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)

    sample_rate = int(sample_rate)
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample_rate: {sample_rate}")

    if sample_rate == TARGET_SAMPLE_RATE:
        return np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)

    gcd = math.gcd(TARGET_SAMPLE_RATE, sample_rate)
    up = TARGET_SAMPLE_RATE // gcd
    down = sample_rate // gcd
    resampled = resample_poly(mono, up, down).astype(np.float32, copy=False)
    return np.clip(resampled, -1.0, 1.0)


def compute_rms_db(samples: np.ndarray, floor_db: float = -90.0) -> float:
    """Compute RMS level in dBFS for float32 audio in [-1.0, 1.0]."""
    if samples.size == 0:
        return floor_db
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float32))))
    if rms <= 1e-9:
        return floor_db
    db = 20.0 * math.log10(rms)
    return max(floor_db, min(0.0, db))


def rms_to_meter_level(samples: np.ndarray, min_db: float = -60.0) -> float:
    """Map RMS dBFS in [min_db, 0] to a normalized [0.0, 1.0] UI meter level."""
    db = compute_rms_db(samples, floor_db=min_db)
    if db <= min_db:
        return 0.0
    return max(0.0, min(1.0, (db - min_db) / abs(min_db)))


def float32_to_int16_pcm(samples: np.ndarray) -> np.ndarray:
    """Convert float32 audio in [-1.0, 1.0] to int16 PCM."""
    if samples.size == 0:
        return np.empty(0, dtype=np.int16)
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)
