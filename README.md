# LocalTranscriber

**100% local, private Windows desktop app** for capturing any Windows audio — **Zoom, Google Meet, Microsoft Teams, Discord, YouTube videos, podcasts, or your microphone** — and transcribing it locally with `faster-whisper` and multi-speaker diarization.

No audio ever leaves your computer.

![LocalTranscriber live transcription screenshot](assets/screenshot.png)

---

## Quick Start

1. Launch **LocalTranscriber** from the Start Menu (or run `launch.vbs` / `run.bat` from source).
2. Select your **Microphone (You)** and **System / Meeting Audio (Remote)** output device.
   - **Calls (Zoom, Meet, Teams, Discord):** Keep both checked, and ensure **System / Meeting Audio** matches the speaker/headphone output your call app uses. Headphones give the cleanest separation between `You` and `Remote`.
   - **YouTube, podcasts, or videos:** Uncheck **Microphone (You)** so it transcribes only the playback audio.
   - **Solo voice notes:** Uncheck **System / Meeting Audio (Remote)** to transcribe only your microphone.
3. Click **Test Audio** and speak or play audio to verify the VU meters respond.
4. Choose your **Model** and **Language** (selecting your spoken language explicitly instead of `Auto-detect` improves accuracy and reduces background-noise hallucinations).
5. Enter an optional meeting title and click **Start Recording**.

---

## Features

- **Bidirectional WASAPI Capture**: Simultaneous microphone + speaker loopback capture with a silence watchdog so remote segments flush promptly even when Windows pauses loopback callbacks during silence.
- **GPU & CPU Whisper Support**: Runs `faster-whisper` (`large-v3-turbo`, `large-v3`, `distil-large-v3`, `medium`, `small`, `base`, `tiny`) on NVIDIA CUDA (`float16`) with automatic fallback to CPU (`int8`).
- **Multi-Speaker Remote Diarization**: Separates distinct voices on **System / Meeting Audio** into `Remote 1`, `Remote 2`, etc. using local CPU `sherpa-onnx` speaker embeddings (`wespeaker_en_voxceleb_resnet34_LM.onnx`, ~25 MB downloaded once on first use), plus **Rename Speakers** to assign real names across the transcript and exports.
- **Noise Gate & Hallucination Filtering**: Built-in Silero VAD + configurable RMS **Noise Gate** in **Settings** to prevent fan/room noise from triggering phantom phrases.
- **Crash-Safe Storage & Exports**: Saves sample-aligned `mic.wav`, `remote.wav`, `mixed.wav`, incremental `transcript.jsonl`, and `transcript.md` / `.txt` / `.srt` / `.json` in `Documents\LocalTranscriber\<timestamp>_<title>\`.
- **Post-Call Polish**: Click **Polish / Re-transcribe Full Audio** after stopping to run a higher-context Whisper pass + global agglomerative speaker clustering (`transcript_polished.*`).

---

## Download Windows Installers (v0.1.0)

No Python or source code needed — download the Windows 10/11 (64-bit) installer for your PC:
- **NVIDIA GPU (CUDA):** [LocalTranscriber-Setup-0.1.0-CUDA.exe](https://github.com/gadgetgourmet/LocalTranscriber/releases/download/v0.1.0/LocalTranscriber-Setup-0.1.0-CUDA.exe) (~1.1 GB — bundles CUDA/cuDNN runtime DLLs for fast `float16` GPU transcription)
- **CPU-only:** [LocalTranscriber-Setup-0.1.0-CPU.exe](https://github.com/gadgetgourmet/LocalTranscriber/releases/download/v0.1.0/LocalTranscriber-Setup-0.1.0-CPU.exe) (~133 MB — smaller download for laptops/PCs without an NVIDIA GPU; defaults to `small` / `int8`)
- **Checksums & All Releases:** [SHA256SUMS.txt](https://github.com/gadgetgourmet/LocalTranscriber/releases/download/v0.1.0/SHA256SUMS.txt) · [All Releases](https://github.com/gadgetgourmet/LocalTranscriber/releases)

> **Windows SmartScreen note:** Unsigned open-source installers may trigger *"Windows protected your PC"*. Click **More info → Run anyway**, and optionally verify the download hash against `SHA256SUMS.txt`.

---

## Run from Source (Developers)

Requirements: Windows 10/11 (64-bit), [`uv`](https://docs.astral.sh/uv/) (installs Python 3.11 automatically).

```powershell
# With NVIDIA GPU (CUDA) support:
uv sync --python 3.11 --extra cuda --group dev --group build

# Or CPU-only (skips ~1.2 GB of NVIDIA runtime wheels):
uv sync --python 3.11 --group dev --group build

# Launch the app:
uv run python -m local_transcriber
```

### Build a Windows Bundle / Installer Locally
```powershell
.\packaging\build.ps1 -Variant cuda   # or -Variant cpu
```
See [CONTRIBUTING.md](CONTRIBUTING.md) for testing and PR guidelines.

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
