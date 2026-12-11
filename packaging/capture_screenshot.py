"""Render a clean screenshot of LocalTranscriber MainWindow to assets/screenshot.png."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QIcon, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from local_transcriber.config import AppConfig  # noqa: E402
from local_transcriber.models import AudioDevice, TranscriptSegment  # noqa: E402
from local_transcriber.ui.main_window import MainWindow  # noqa: E402
from local_transcriber.ui.theme import APP_STYLESHEET, get_app_icon_path  # noqa: E402


def main() -> None:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)

    icon_path = get_app_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))

    root = Path(__file__).resolve().parents[1]
    out_path = root / "assets" / "screenshot.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        cfg = AppConfig(
            output_dir=str(tmp_dir),
            model_name="large-v3-turbo",
            language="en",
            compute_type="float16",
            device="cuda",
        )
        win = MainWindow(
            config=cfg,
            config_path=tmp_dir / "config.json",
            load_model_on_start=False,
            enumerate_devices_on_start=False,
        )
        win.resize(1100, 720)

        mics = [
            AudioDevice(
                index=1,
                name="Headset Microphone (USB Audio)",
                is_loopback=False,
                is_default=True,
                sample_rate=48000,
                channels=1,
            ),
        ]
        loopbacks = [
            AudioDevice(
                index=2,
                name="Headphones (Realtek USB Audio) [Loopback]",
                is_loopback=True,
                is_default=True,
                sample_rate=48000,
                channels=2,
            ),
        ]
        win.populate_devices(mics, loopbacks)

        # Realistic active recording state
        win.gpu_pill.setText("NVIDIA GeForce RTX 4060 Ti (16 GB) • large-v3-turbo (float16)")
        win.gpu_pill.set_variant("success")

        win.lang_combo.setCurrentIndex(win.lang_combo.findData("en"))
        win.title_edit.setText("Q4 Product Roadmap Sync")
        win._set_recording_ui(True)
        win.timer_lbl.setText("00:14:28")
        win.stats_pill.setText("6 seg • 0.18s")
        win.stats_pill.set_variant("danger")

        win.mic_meter.set_level(0.58)
        win.remote_meter.set_level(0.74)

        sample_segments = [
            TranscriptSegment(
                id="s1",
                channel="remote",
                speaker="Alex",
                speaker_id="remote_1",
                start_sec=812.0,
                end_sec=820.5,
                text="Let's finalize the Windows installer checklist before we cut the v0.1.0 release tag.",
            ),
            TranscriptSegment(
                id="s2",
                channel="mic",
                speaker="You",
                speaker_id="mic",
                start_sec=821.2,
                end_sec=829.8,
                text="Both CPU and NVIDIA CUDA builds are automated in GitHub Actions now, and the smoke tests are green.",
            ),
            TranscriptSegment(
                id="s3",
                channel="remote",
                speaker="Priya",
                speaker_id="remote_2",
                start_sec=831.0,
                end_sec=841.4,
                text="Nice! Did we verify speaker diarization stays on CPU so it doesn't compete with Whisper for VRAM?",
            ),
            TranscriptSegment(
                id="s4",
                channel="mic",
                speaker="You",
                speaker_id="mic",
                start_sec=842.0,
                end_sec=850.5,
                text="Yep—sherpa-onnx runs on CPU while Whisper uses float16 on CUDA, and users can rename speakers anytime.",
            ),
            TranscriptSegment(
                id="s5",
                channel="remote",
                speaker="Priya",
                speaker_id="remote_2",
                start_sec=851.8,
                end_sec=859.0,
                text="Great, let's also add a screenshot to the README so folks know what the UI looks like before installing.",
            ),
        ]
        for seg in sample_segments:
            win.add_segment(seg)

        win.set_interim_segment(
            TranscriptSegment(
                id="s6",
                channel="remote",
                speaker="Alex",
                speaker_id="remote_1",
                start_sec=860.0,
                end_sec=864.2,
                text="Sounds good, I'll review the release notes right after",
            )
        )
        win.status_bar.showMessage("Recording to Documents\\LocalTranscriber\\2026-12-11_08-00-12_Q4_Product_Roadmap_Sync")

        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        win.show()
        for _ in range(5):
            app.processEvents()

        pixmap = QPixmap(win.size())
        win.render(pixmap)
        pixmap.save(str(out_path), "PNG")

        win.close()
        app.processEvents()

    print("Saved screenshot to:", out_path)


if __name__ == "__main__":
    main()
