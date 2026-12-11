"""Application entry point for LocalTranscriber."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Must register NVIDIA cuBLAS/cuDNN DLL paths before importing CTranslate2 / faster-whisper.
from local_transcriber.cuda_setup import configure_cuda_dlls, get_gpu_info

configure_cuda_dlls()

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from local_transcriber import __app_name__, __version__  # noqa: E402
from local_transcriber.ui.main_window import MainWindow  # noqa: E402
from local_transcriber.ui.theme import APP_STYLESHEET, get_app_icon_path  # noqa: E402


def _run_smoke_test(app: QApplication) -> int:
    """Verify frozen or source runtime imports, assets, and Qt window construction."""
    import faster_whisper
    import pyaudiowpatch  # noqa: F401
    import sherpa_onnx  # noqa: F401

    vad_asset = Path(faster_whisper.__file__).resolve().parent / "assets" / "silero_vad_v6.onnx"
    gpu = get_gpu_info()
    window = MainWindow(load_model_on_start=False, enumerate_devices_on_start=False)
    window.close()
    app.processEvents()

    payload = {
        "version": __version__,
        "frozen": bool(getattr(sys, "frozen", False)),
        "cuda_available": bool(gpu.get("cuda_available", False)),
        "gpu_name": gpu.get("gpu_name", ""),
        "vad_asset_exists": vad_asset.is_file(),
        "icon_exists": get_app_icon_path() is not None,
    }
    print(json.dumps(payload))
    return 0 if payload["vad_asset_exists"] else 1


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("LocalTranscriber")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)

    icon_path = get_app_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))

    if "--smoke-test" in sys.argv:
        return _run_smoke_test(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
