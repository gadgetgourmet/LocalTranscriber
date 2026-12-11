# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for LocalTranscriber macOS Apple Silicon (.app bundle)."""

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = ROOT / "src"
VERSION = os.environ.get("LOCAL_TRANSCRIBER_VERSION", "0.1.0")

icns_path = ROOT / "build" / "macos" / "icon.icns"
icon_file = str(icns_path) if icns_path.is_file() else str(ROOT / "assets" / "icon.png")

datas = [
    (str(ROOT / "assets" / "icon.png"), "assets"),
]
binaries = []

helper_bin = ROOT / "build" / "macos" / "LocalTranscriberAudioHelper"
if helper_bin.is_file():
    binaries.append((str(helper_bin), "bin"))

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

# Collect Silero VAD ONNX asset
datas += collect_data_files("faster_whisper")

for pkg in ("sherpa_onnx", "onnxruntime", "sounddevice", "mlx", "mlx_whisper"):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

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
    icon=icon_file,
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

app = BUNDLE(
    coll,
    name="LocalTranscriber.app",
    icon=icon_file,
    bundle_identifier="io.github.gadgetgourmet.localtranscriber",
    info_plist={
        "CFBundleName": "LocalTranscriber",
        "CFBundleDisplayName": "LocalTranscriber",
        "CFBundleVersion": VERSION,
        "CFBundleShortVersionString": VERSION,
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "LocalTranscriber captures your microphone locally to transcribe your side of meetings and voice memos."
        ),
        "NSScreenCaptureUsageDescription": (
            "LocalTranscriber uses macOS System Audio Recording (ScreenCaptureKit) to transcribe meetings, YouTube, and media locally."
        ),
    },
)
