"""Offscreen PySide6 smoke tests for MainWindow."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from local_transcriber.config import AppConfig
from local_transcriber.models import AudioDevice, TranscriptSegment
from local_transcriber.ui.main_window import MainWindow


def test_main_window_offscreen_workflow(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(output_dir=str(tmp_path))

    win = MainWindow(
        config=cfg,
        config_path=tmp_path / "config.json",
        load_model_on_start=False,
        enumerate_devices_on_start=False,
    )

    mics = [
        AudioDevice(index=1, name="USB Condenser Mic", is_loopback=False, is_default=True, sample_rate=48000, channels=1),
    ]
    loopbacks = [
        AudioDevice(index=2, name="Headphones (Realtek) [Loopback]", is_loopback=True, is_default=True, sample_rate=48000, channels=2),
    ]
    win.populate_devices(mics, loopbacks)
    assert win.mic_combo.count() == 1
    assert win.remote_combo.count() == 1

    # Add segments out of order -> must display chronologically with multi-speaker IDs
    win.add_segment(
        TranscriptSegment(
            id="2", channel="mic", speaker="You", speaker_id="mic",
            start_sec=10.0, end_sec=12.0, text="I agree with that plan.",
        )
    )
    win.add_segment(
        TranscriptSegment(
            id="1", channel="remote", speaker="Remote 1", speaker_id="remote_1",
            start_sec=2.0, end_sec=8.0, text="Welcome to the Zoom call.",
        )
    )
    win.add_segment(
        TranscriptSegment(
            id="4", channel="remote", speaker="Remote 2", speaker_id="remote_2",
            start_sec=15.0, end_sec=17.0, text="Thanks for joining everyone.",
        )
    )
    win.set_interim_segment(
        TranscriptSegment(
            id="3", channel="remote", speaker="Remote 1", speaker_id="remote_1",
            start_sec=13.0, end_sec=14.5, text="Also check the metrics",
        )
    )

    plain = win.get_plain_text()
    assert plain.index("Welcome to the Zoom call.") < plain.index("I agree with that plan.")

    rendered_html = win.transcript_view.toPlainText()
    assert "Welcome to the Zoom call." in rendered_html
    assert "Also check the metrics..." in rendered_html

    # Dynamic speaker filter should contain All, You, Remote 1, Remote 2
    filter_ids = [win.speaker_filter_combo.itemData(i) for i in range(win.speaker_filter_combo.count())]
    assert "remote_1" in filter_ids and "remote_2" in filter_ids

    # Filter to Remote 2 only
    r2_idx = win.speaker_filter_combo.findData("remote_2")
    win.speaker_filter_combo.setCurrentIndex(r2_idx)
    assert "Thanks for joining everyone." in win.transcript_view.toPlainText()
    assert "Welcome to the Zoom call." not in win.transcript_view.toPlainText()
    win.speaker_filter_combo.setCurrentIndex(0)

    # Rename Remote 1 -> Alex and verify transcript + exports update
    win.apply_speaker_renames({"remote_1": "Alex"})
    assert "Alex:" in win.transcript_view.toPlainText()
    assert "Alex (live):" in win.transcript_view.toPlainText()

    # Test search filter
    win.search_edit.setText("metrics")
    assert "I agree" not in win.transcript_view.toPlainText()
    assert "Also check the metrics" in win.transcript_view.toPlainText()

    win.search_edit.clear()
    win._export_current_session()
    assert (tmp_path / "transcript.md").is_file()
    assert (tmp_path / "transcript.srt").is_file()
    assert "Alex:" in (tmp_path / "transcript.md").read_text(encoding="utf-8")

    win.close()
    app.processEvents()
