# LocalTranscriber

**100% local, private Windows & Apple Silicon Mac desktop app** for capturing any computer audio — **Zoom, Google Meet, Microsoft Teams, Discord, YouTube videos, podcasts, or your microphone** — and transcribing it locally with Whisper GPU acceleration (`faster-whisper` on NVIDIA CUDA, `mlx-whisper` on Apple Silicon) and multi-speaker diarization.

No audio ever leaves your computer.

![LocalTranscriber live transcription screenshot](assets/screenshot.png)

---

## Quick Start

1. Launch **LocalTranscriber** (from the Start Menu on Windows, `/Applications` on macOS, or `launch.vbs` / `run.bat` from source).
2. Select your **Microphone (You)** and **System / Meeting Audio (Remote)** output device.
   - **Windows:** Choose the playback device your call or media app uses (headphones give the cleanest separation between `You` and `Remote`).
   - **macOS (Apple Silicon, macOS 13+):** Keep the default **`System Audio (macOS ScreenCaptureKit)`** source selected — no BlackHole or virtual audio driver needed (grant Microphone + Screen & System Audio Recording permissions when macOS prompts).
   - **YouTube, podcasts, or videos:** Uncheck **Microphone (You)** so it transcribes only the playback audio.
   - **Solo voice notes:** Uncheck **System / Meeting Audio (Remote)** to transcribe only your microphone.
3. Click **Test Audio** and speak or play audio to verify the VU meters respond.
4. Choose your **Model** and **Language** (selecting your spoken language explicitly instead of `Auto-detect` improves accuracy and reduces background-noise hallucinations).
5. Enter an optional meeting title and click **Start Recording**.

---

## Features

- **Native System Audio Loopback (Windows + macOS)**: Uses Windows WASAPI loopback (`PyAudioWPatch`) and macOS `ScreenCaptureKit` (plus `sounddevice` for mics) with a silence watchdog so remote segments flush promptly even when playback pauses.
- **GPU & CPU Whisper Acceleration**:
  - **Windows NVIDIA GPU:** `faster-whisper` (`float16` CUDA) with automatic CPU `int8` fallback.
  - **macOS Apple Silicon (M1–M4):** `mlx-whisper` running natively on Apple Metal GPU (`float16`), defaulting to `large-v3-turbo`.
- **Multi-Speaker Remote Diarization**: Separates distinct voices on **System / Meeting Audio** into `Remote 1`, `Remote 2`, etc. using local CPU `sherpa-onnx` speaker embeddings (`wespeaker_en_voxceleb_resnet34_LM.onnx`, ~25 MB downloaded once on first use), plus **Rename Speakers** to assign real names across the transcript and exports.
- **Noise Gate & Hallucination Filtering**: Built-in Silero VAD + configurable RMS **Noise Gate** in **Settings** to prevent fan/room noise from triggering phantom phrases.
- **Crash-Safe Storage & Exports**: Saves sample-aligned `mic.wav`, `remote.wav`, `mixed.wav`, incremental `transcript.jsonl`, and `transcript.md` / `.txt` / `.srt` / `.json` in `Documents/LocalTranscriber/<timestamp>_<title>/`.
- **Post-Call Polish**: Click **Polish / Re-transcribe Full Audio** after stopping to run a higher-context Whisper pass + global agglomerative speaker clustering (`transcript_polished.*`).

---

## Download Installers

No Python or source code needed:
- **Windows 10/11 (64-bit, v0.1.0):**
  - **NVIDIA GPU (CUDA):** [LocalTranscriber-Setup-0.1.0-CUDA.exe](https://github.com/gadgetgourmet/LocalTranscriber/releases/download/v0.1.0/LocalTranscriber-Setup-0.1.0-CUDA.exe) (~1.1 GB — bundles CUDA/cuDNN runtime DLLs for fast `float16` GPU transcription)
  - **CPU-only:** [LocalTranscriber-Setup-0.1.0-CPU.exe](https://github.com/gadgetgourmet/LocalTranscriber/releases/download/v0.1.0/LocalTranscriber-Setup-0.1.0-CPU.exe) (~133 MB — smaller download for laptops/PCs without an NVIDIA GPU; defaults to `small` / `int8`)
- **macOS Apple Silicon (M1–M4, macOS 13+):**
  - Download `LocalTranscriber-<version>-macOS-arm64.dmg` from the [Releases](https://github.com/gadgetgourmet/LocalTranscriber/releases) page (built automatically on tagged releases).
- **Checksums & All Releases:** [SHA256SUMS.txt](https://github.com/gadgetgourmet/LocalTranscriber/releases/download/v0.1.0/SHA256SUMS.txt) · [All Releases](https://github.com/gadgetgourmet/LocalTranscriber/releases)

> **Unsigned app notes:**
> - **Windows SmartScreen:** Click **More info → Run anyway**, and optionally verify the hash against `SHA256SUMS.txt`.
> - **macOS Gatekeeper:** Drag `LocalTranscriber.app` into **Applications**, then right-click → **Open** on first launch (or run `xattr -cr /Applications/LocalTranscriber.app`).

---

## Run from Source (Developers)

Requirements: Windows 10/11 (64-bit) or macOS 13+ (Apple Silicon M1–M4), and [`uv`](https://docs.astral.sh/uv/) (installs Python 3.11 automatically).

```powershell
# Windows with NVIDIA GPU (CUDA) support:
uv sync --python 3.11 --extra cuda --group dev --group build

# Windows CPU-only or macOS Apple Silicon (Metal MLX):
uv sync --python 3.11 --group dev --group build

# Launch the app:
uv run python -m local_transcriber
```

*(On macOS from source, compile the ScreenCaptureKit helper once before running: `mkdir -p build/macos && swiftc -swift-version 5 -O -parse-as-library -target arm64-apple-macosx13.0 packaging/macos/SystemAudioCapture.swift -o build/macos/LocalTranscriberAudioHelper`.)*

### Build Installers Locally
```powershell
# Windows:
.\packaging\build.ps1 -Variant cuda   # or -Variant cpu
```
```bash
# macOS Apple Silicon (.app + .dmg):
./packaging/build_macos.sh 0.1.0
```
See [CONTRIBUTING.md](CONTRIBUTING.md) for testing and PR guidelines.

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
