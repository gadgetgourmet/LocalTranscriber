"""Audio device enumeration for Windows (PyAudioWPatch WASAPI) and macOS (sounddevice + ScreenCaptureKit)."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Iterator

from local_transcriber.models import AudioDevice

MACOS_SYSTEM_AUDIO_INDEX = -100
_VIRTUAL_LOOPBACK_HINTS = ("blackhole", "loopback", "soundflower", "existential")


@contextmanager
def _pyaudio_session() -> Iterator[object]:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        yield p
    finally:
        p.terminate()


def _list_audio_devices_windows() -> tuple[list[AudioDevice], list[AudioDevice]]:
    import pyaudiowpatch as pyaudio

    mics: list[AudioDevice] = []
    loopbacks: list[AudioDevice] = []

    with _pyaudio_session() as p:
        wasapi_info = None
        default_mic_index = -1
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_mic_index = int(wasapi_info.get("defaultInputDevice", -1))
        except OSError:
            wasapi_info = None

        wasapi_api_index = int(wasapi_info["index"]) if wasapi_info is not None else -1

        default_loopback_index = -1
        try:
            default_lb = p.get_default_wasapi_loopback()
            default_loopback_index = int(default_lb["index"])
        except Exception:
            default_loopback_index = -1

        device_count = p.get_device_count()
        fallback_mics: list[AudioDevice] = []
        for idx in range(device_count):
            try:
                info = p.get_device_info_by_index(idx)
            except Exception:
                continue

            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            if info.get("isLoopbackDevice", False):
                continue

            host_idx = int(info.get("hostApi", -1))
            try:
                host_name = str(p.get_host_api_info_by_index(host_idx).get("name", ""))
            except Exception:
                host_name = ""

            dev = AudioDevice(
                index=int(info["index"]),
                name=str(info["name"]).strip(),
                is_loopback=False,
                is_default=(int(info["index"]) == default_mic_index),
                sample_rate=max(8000, int(round(float(info.get("defaultSampleRate", 48000))))),
                channels=max(1, int(info.get("maxInputChannels", 1))),
                host_api=host_name or "Windows WASAPI",
            )
            if wasapi_api_index >= 0 and host_idx == wasapi_api_index:
                mics.append(dev)
            else:
                fallback_mics.append(dev)

        if not mics:
            mics = fallback_mics

        if mics and not any(m.is_default for m in mics):
            first = mics[0]
            mics[0] = AudioDevice(
                index=first.index,
                name=first.name,
                is_loopback=False,
                is_default=True,
                sample_rate=first.sample_rate,
                channels=first.channels,
                host_api=first.host_api,
            )

        try:
            for lb in p.get_loopback_device_info_generator():
                idx = int(lb["index"])
                loopbacks.append(
                    AudioDevice(
                        index=idx,
                        name=str(lb["name"]).strip(),
                        is_loopback=True,
                        is_default=(idx == default_loopback_index),
                        sample_rate=max(8000, int(round(float(lb.get("defaultSampleRate", 48000))))),
                        channels=max(1, int(lb.get("maxInputChannels", 2))),
                        host_api="Windows WASAPI",
                    )
                )
        except Exception:
            pass

        if loopbacks and not any(lb.is_default for lb in loopbacks):
            first = loopbacks[0]
            loopbacks[0] = AudioDevice(
                index=first.index,
                name=first.name,
                is_loopback=True,
                is_default=True,
                sample_rate=first.sample_rate,
                channels=first.channels,
                host_api=first.host_api,
            )

    mics.sort(key=lambda d: (not d.is_default, d.name.lower()))
    loopbacks.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return mics, loopbacks


def _list_audio_devices_macos() -> tuple[list[AudioDevice], list[AudioDevice]]:
    import sounddevice as sd

    mics: list[AudioDevice] = []
    virtual_loopbacks: list[AudioDevice] = []
    fallback_mics: list[AudioDevice] = []

    default_in = -1
    try:
        defaults = sd.default.device
        if defaults is not None and len(defaults) >= 1 and defaults[0] is not None:
            default_in = int(defaults[0])
    except Exception:
        default_in = -1

    devices = sd.query_devices()
    for idx, info in enumerate(devices):
        max_in = int(info.get("max_input_channels", 0))
        if max_in <= 0:
            continue

        name = str(info.get("name", f"Input {idx}")).strip()
        lowered = name.lower()
        sr = max(8000, int(round(float(info.get("default_samplerate", 48000)))))
        is_virtual = any(hint in lowered for hint in _VIRTUAL_LOOPBACK_HINTS)

        if is_virtual:
            virtual_loopbacks.append(
                AudioDevice(
                    index=idx,
                    name=name,
                    is_loopback=True,
                    is_default=False,
                    sample_rate=sr,
                    channels=min(2, max_in),
                    host_api="CoreAudio",
                )
            )
            fallback_mics.append(
                AudioDevice(
                    index=idx,
                    name=name,
                    is_loopback=False,
                    is_default=(idx == default_in),
                    sample_rate=sr,
                    channels=min(2, max_in),
                    host_api="CoreAudio",
                )
            )
        else:
            mics.append(
                AudioDevice(
                    index=idx,
                    name=name,
                    is_loopback=False,
                    is_default=(idx == default_in),
                    sample_rate=sr,
                    channels=min(2, max_in),
                    host_api="CoreAudio",
                )
            )

    if not mics:
        mics = fallback_mics

    if mics and not any(m.is_default for m in mics):
        first = mics[0]
        mics[0] = AudioDevice(
            index=first.index,
            name=first.name,
            is_loopback=False,
            is_default=True,
            sample_rate=first.sample_rate,
            channels=first.channels,
            host_api=first.host_api,
        )

    mics.sort(key=lambda d: (not d.is_default, d.name.lower()))
    virtual_loopbacks.sort(key=lambda d: d.name.lower())

    loopbacks = [
        AudioDevice(
            index=MACOS_SYSTEM_AUDIO_INDEX,
            name="System Audio (macOS ScreenCaptureKit)",
            is_loopback=True,
            is_default=True,
            sample_rate=48000,
            channels=1,
            host_api="ScreenCaptureKit",
        )
    ] + virtual_loopbacks
    return mics, loopbacks


def list_audio_devices() -> tuple[list[AudioDevice], list[AudioDevice]]:
    """Enumerate microphones and system/loopback audio devices for the active OS."""
    if sys.platform == "darwin":
        return _list_audio_devices_macos()
    return _list_audio_devices_windows()


def find_device_by_name(devices: list[AudioDevice], target_name: str) -> AudioDevice | None:
    """Resolve a saved device name to an AudioDevice, falling back to the default device."""
    if not devices:
        return None
    if target_name:
        for dev in devices:
            if dev.name == target_name:
                return dev
        lowered = target_name.lower()
        for dev in devices:
            if lowered in dev.name.lower():
                return dev
    for dev in devices:
        if dev.is_default:
            return dev
    return devices[0]
