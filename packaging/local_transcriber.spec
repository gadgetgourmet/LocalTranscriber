# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for LocalTranscriber (--onedir Windows desktop distribution)."""

import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = ROOT / "src"

def _find_nvidia_root() -> Path | None:
    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc)
            if p.is_dir():
                return p
    fallback = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    return fallback if fallback.is_dir() else None


nv_root = _find_nvidia_root()
variant = os.environ.get("LOCAL_TRANSCRIBER_VARIANT", "").strip().lower()
if not variant:
    variant = "cuda" if (nv_root and (nv_root / "cudnn" / "bin").is_dir()) else "cpu"

datas = [
    (str(ROOT / "assets" / "icon.ico"), "assets"),
    (str(ROOT / "assets" / "icon.png"), "assets"),
]
binaries = []
hiddenimports = [
    "local_transcriber",
    "local_transcriber.cuda_setup",
    "local_transcriber.audio.capture",
    "local_transcriber.audio.devices",
    "local_transcriber.audio.resample",
    "local_transcriber.audio.vad",
    "local_transcriber.diarization.diarizer",
    "local_transcriber.storage.exporter",
    "local_transcriber.storage.recorder",
    "local_transcriber.transcription.engine",
    "local_transcriber.transcription.worker",
    "local_transcriber.ui.main_window",
    "local_transcriber.ui.settings_dialog",
    "local_transcriber.ui.speaker_dialog",
    "scipy.cluster.hierarchy",
    "scipy.spatial.distance",
    "scipy.signal",
]

# Collect faster-whisper assets (silero_vad_v6.onnx)
datas += collect_data_files("faster_whisper")

# Collect native libraries and Python bindings cleanly
for pkg in ("sherpa_onnx", "onnxruntime", "ctranslate2", "pyaudiowpatch"):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

if variant == "cuda" and nv_root is not None:
    for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
        bin_dir = nv_root / sub / "bin"
        if bin_dir.is_dir():
            for dll in bin_dir.glob("*.dll"):
                binaries.append((str(dll), f"nvidia/{sub}/bin"))

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtSql",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
    "PySide6.QtWebChannel",
    "PySide6.QtTest",
    "tkinter",
    "matplotlib",
    "IPython",
]

a = Analysis(
    [str(SRC_DIR / "local_transcriber" / "__main__.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LocalTranscriber",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ROOT / "assets" / "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="LocalTranscriber",
)
