# LocalTranscriber

**100% local, private Windows desktop app** for capturing bidirectional Zoom meeting audio (your microphone + Zoom speaker loopback) and transcribing it locally with `faster-whisper` and multi-speaker diarization.

No audio ever leaves your computer.

![LocalTranscriber live transcription screenshot](assets/screenshot.png)

---

## Download (No Python or Source Code Needed)

Grab the latest Windows 10/11 (64-bit) installer from the **Releases** tab on GitHub:
- **`LocalTranscriber-Setup-<version>-CUDA.exe`** — Recommended if you have an **NVIDIA GPU** (bundles CUDA/cuDNN runtime DLLs for fast `float16` GPU inference).
- **`LocalTranscriber-Setup-<version>-CPU.exe`** — Smaller download for **CPU-only** laptops/PCs (automatically uses `small` / `int8` on CPU).

> **Windows SmartScreen note:** Unsigned open-source installers may trigger *"Windows protected your PC"*. Click **More info → Run anyway**, and optionally verify the download hash against `SHA256SUMS.txt`.

---

## Quick Start

1. Launch **LocalTranscriber** from the Start Menu (or run `launch.vbs` / `run.bat` from source).
2. Select your **Microphone (You)** and **Speaker / Zoom Audio (Remote)** output device.
   - Make sure **Speaker / Zoom Audio** matches the playback device selected inside Zoom's Audio Settings (*Speaker*). Headphones give the cleanest separation between `You` and `Remote`.
3. Click **Test Audio** and speak or play audio in Zoom to verify both VU meters respond.
4. Choose your **Model** and **Language** (selecting your spoken language explicitly instead of `Auto-detect` improves accuracy and reduces background-noise hallucinations).
5. Enter an optional meeting title and click **Start Recording**.

---

## Features

- **Bidirectional WASAPI Capture**: Simultaneous microphone + speaker loopback capture with a silence watchdog so remote segments flush promptly even when Windows pauses loopback callbacks during silence.
- **GPU & CPU Whisper Support**: Runs `faster-whisper` (`large-v3-turbo`, `large-v3`, `distil-large-v3`, `medium`, `small`, `base`, `tiny`) on NVIDIA CUDA (`float16`) with automatic fallback to CPU (`int8`).
- **Multi-Speaker Remote Diarization**: Separates remote Zoom participants into `Remote 1`, `Remote 2`, etc. using local CPU `sherpa-onnx` speaker embeddings (`wespeaker_en_voxceleb_resnet34_LM.onnx`, ~25 MB downloaded once on first use), plus **Rename Speakers** to assign real names across the transcript and exports.
- **Noise Gate & Hallucination Filtering**: Built-in Silero VAD + configurable RMS **Noise Gate** in **Settings** to prevent fan/room noise from triggering phantom phrases.
- **Crash-Safe Storage & Exports**: Saves sample-aligned `mic.wav`, `remote.wav`, `mixed.wav`, incremental `transcript.jsonl`, and `transcript.md` / `.txt` / `.srt` / `.json` in `Documents\LocalTranscriber\<timestamp>_<title>\`.
- **Post-Call Polish**: Click **Polish / Re-transcribe Full Audio** after stopping to run a higher-context Whisper pass + global agglomerative speaker clustering (`transcript_polished.*`).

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
