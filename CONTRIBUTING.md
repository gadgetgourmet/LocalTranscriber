# Contributing to LocalTranscriber

Thank you for contributing to LocalTranscriber!

## Development Setup

### Prerequisites
- Windows 10 or Windows 11 (64-bit)
- Python 3.11 (managed automatically by [`uv`](https://docs.astral.sh/uv/))
- Optional: NVIDIA GPU with recent drivers for CUDA acceleration

### Install Dependencies

For **NVIDIA GPU (CUDA)** development:
```powershell
uv sync --python 3.11 --extra cuda --group dev --group build
```

For **CPU-only** development (skips ~1.2 GB of NVIDIA runtime wheels):
```powershell
uv sync --python 3.11 --group dev --group build
```

### Run from Source
```powershell
uv run python -m local_transcriber
```

### Run Tests
```powershell
uv run pytest -v
```
On machines without an NVIDIA GPU, run with:
```powershell
$env:LOCAL_TRANSCRIBER_CPU_CI = "1"
uv run pytest -v
```

### Build Windows Bundle & Installer Locally
```powershell
# Build PyInstaller bundle (+ Inno Setup installer if iscc is installed)
.\packaging\build.ps1 -Variant cuda
# Or CPU-only:
.\packaging\build.ps1 -Variant cpu
```

## Pull Requests
1. Keep changes focused and well-tested (`uv run pytest -v` should pass).
2. Preserve offline/privacy guarantees — no telemetry or external audio uploads.
3. Update `README.md` if you add or change user-facing settings or shortcuts.
