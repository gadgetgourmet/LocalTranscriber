"""Main PySide6 desktop window for bidirectional Windows audio capture and Whisper transcription."""

from __future__ import annotations

import html
import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QIcon, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from local_transcriber import __version__
from local_transcriber.audio.capture import DualAudioCapture
from local_transcriber.audio.devices import find_device_by_name, list_audio_devices
from local_transcriber.config import AVAILABLE_LANGUAGES, AVAILABLE_MODELS, AppConfig, get_config_path
from local_transcriber.cuda_setup import get_gpu_info
from local_transcriber.models import AudioDevice, SessionInfo, TranscriptSegment, Utterance
from local_transcriber.storage.exporter import (
    export_session,
    format_timestamp_hms,
    render_txt,
    sort_segments,
)
from local_transcriber.storage.recorder import SessionRecorder
from local_transcriber.transcription.worker import TranscriptionWorker
from local_transcriber.ui.settings_dialog import SettingsDialog
from local_transcriber.ui.speaker_dialog import SpeakerRenameDialog
from local_transcriber.ui.theme import get_app_icon_path, get_speaker_color
from local_transcriber.ui.widgets import LevelMeter, StatusPill


class _CaptureBridge(QObject):
    """Thread-safe signal bridge from AudioProcessorThread to Qt GUI thread."""

    level_changed = Signal(str, float)
    utterance_ready = Signal(object)
    status_message = Signal(str)
    error_message = Signal(str)


class MainWindow(QMainWindow):
    """Primary desktop interface for LocalTranscriber."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        config_path: Path | None = None,
        load_model_on_start: bool = True,
        enumerate_devices_on_start: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle(f"LocalTranscriber v{__version__} — Live Local Whisper Transcription")
        self.resize(1040, 760)
        self.setMinimumSize(860, 620)
        icon_path = get_app_icon_path()
        if icon_path is not None:
            self.setWindowIcon(QIcon(str(icon_path)))

        self._config_path = config_path
        if config is not None:
            self._config = config
        else:
            target_cfg = config_path or get_config_path()
            try:
                has_saved = target_cfg.is_file()
            except OSError:
                has_saved = False
            if has_saved:
                self._config = AppConfig.load(config_path)
            else:
                gpu = get_gpu_info()
                self._config = AppConfig.default_for_hardware(
                    bool(gpu.get("cuda_available", False)),
                    mlx_available=bool(gpu.get("mlx_available", False)),
                )
        self._mics: list[AudioDevice] = []
        self._loopbacks: list[AudioDevice] = []
        self._segments: list[TranscriptSegment] = []
        self._interims: dict[str, TranscriptSegment] = {}
        self._speaker_names: dict[str, str] = {}

        self._recorder: SessionRecorder | None = None
        self._last_session_info: SessionInfo | None = None
        self._last_session_dir: Path | None = None
        self._model_ready_flag = False
        self._is_polishing = False

        # Thread-safe bridge for audio capture callbacks
        self._bridge = _CaptureBridge()
        self._bridge.level_changed.connect(self._on_audio_level)
        self._bridge.utterance_ready.connect(self._on_utterance_captured)
        self._bridge.status_message.connect(self._on_status_note)
        self._bridge.error_message.connect(self._on_capture_error)

        self._capture = DualAudioCapture(
            on_level=lambda ch, lvl: self._bridge.level_changed.emit(ch, lvl),
            on_utterance=lambda utt: self._bridge.utterance_ready.emit(utt),
            on_audio_chunk=self._on_audio_chunk_direct,
            on_status=lambda msg: self._bridge.status_message.emit(msg),
            on_error=lambda err: self._bridge.error_message.emit(err),
        )

        # Dedicated worker QThread owning faster-whisper model
        self._worker_thread = QThread(self)
        self._worker = TranscriptionWorker()
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.start_loop)
        self._worker.model_loading.connect(self._on_model_loading)
        self._worker.model_ready.connect(self._on_model_ready)
        self._worker.model_error.connect(self._on_model_error)
        self._worker.diarizer_status.connect(self._on_status_note)
        self._worker.segment_ready.connect(self._on_segment_ready)
        self._worker.interim_ready.connect(self._on_interim_ready)
        self._worker.inference_stats.connect(self._on_inference_stats)
        self._worker.retranscribe_progress.connect(self._on_retranscribe_progress)
        self._worker.retranscribe_done.connect(self._on_retranscribe_done)
        self._worker.retranscribe_error.connect(self._on_retranscribe_error)
        self._worker_thread.start()

        self._worker.set_language(self._config.whisper_language)
        self._worker.configure_diarization(
            self._config.diarize_remote,
            self._config.remote_label,
            self._config.diarize_threshold,
            self._config.diarize_max_speakers,
        )

        # UI timer for elapsed session clock
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(250)
        self._clock_timer.timeout.connect(self._update_elapsed_clock)

        self._build_ui()
        self._init_gpu_badge()

        if enumerate_devices_on_start:
            self.refresh_devices()

        if load_model_on_start:
            self._trigger_model_load()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(12)

        # ── Header bar ──────────────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(10)

        title_lbl = QLabel("LocalTranscriber")
        title_lbl.setObjectName("AppTitle")
        header.addWidget(title_lbl)

        self.gpu_pill = StatusPill("Checking GPU...", "neutral")
        header.addWidget(self.gpu_pill)

        header.addStretch(1)

        header.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        for m in AVAILABLE_MODELS:
            self.model_combo.addItem(m, m)
        m_idx = self.model_combo.findData(self._config.model_name)
        if m_idx >= 0:
            self.model_combo.setCurrentIndex(m_idx)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        header.addWidget(self.model_combo)

        header.addWidget(QLabel("Language:"))
        self.lang_combo = QComboBox()
        for code, label in AVAILABLE_LANGUAGES:
            self.lang_combo.addItem(label, code)
        l_idx = self.lang_combo.findData(self._config.language)
        if l_idx >= 0:
            self.lang_combo.setCurrentIndex(l_idx)
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)
        header.addWidget(self.lang_combo)

        self.settings_btn = QPushButton("Settings")
        self.settings_btn.clicked.connect(self._open_settings)
        header.addWidget(self.settings_btn)

        self.open_root_btn = QPushButton("Recordings")
        self.open_root_btn.setToolTip("Open output folder containing all recorded sessions")
        self.open_root_btn.clicked.connect(self._open_output_root)
        header.addWidget(self.open_root_btn)

        root.addLayout(header)

        # ── Audio Sources Card ──────────────────────────────────────────────────
        audio_card = QFrame()
        audio_card.setObjectName("Card")
        audio_layout = QGridLayout(audio_card)
        audio_layout.setContentsMargins(14, 12, 14, 12)
        audio_layout.setHorizontalSpacing(12)
        audio_layout.setVerticalSpacing(8)

        self.mic_check = QCheckBox(f"Microphone ({self._config.mic_label})")
        self.mic_check.setChecked(self._config.mic_enabled)
        self.mic_check.toggled.connect(self._on_source_toggled)
        audio_layout.addWidget(self.mic_check, 0, 0)

        self.mic_combo = QComboBox()
        self.mic_combo.setMinimumWidth(340)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_selected)
        audio_layout.addWidget(self.mic_combo, 0, 1)

        self.mic_meter = LevelMeter()
        audio_layout.addWidget(self.mic_meter, 0, 2)

        self.remote_check = QCheckBox(f"System / Meeting Audio ({self._config.remote_label})")
        self.remote_check.setChecked(self._config.remote_enabled)
        self.remote_check.toggled.connect(self._on_source_toggled)
        audio_layout.addWidget(self.remote_check, 1, 0)

        self.remote_combo = QComboBox()
        self.remote_combo.setMinimumWidth(340)
        self.remote_combo.currentIndexChanged.connect(self._on_remote_selected)
        audio_layout.addWidget(self.remote_combo, 1, 1)

        self.remote_meter = LevelMeter()
        audio_layout.addWidget(self.remote_meter, 1, 2)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(6)
        self.refresh_btn = QPushButton("Refresh Devices")
        self.refresh_btn.clicked.connect(self.refresh_devices)
        btn_col.addWidget(self.refresh_btn)

        self.test_audio_btn = QPushButton("Test Audio")
        self.test_audio_btn.setObjectName("TestAudioButton")
        self.test_audio_btn.setProperty("testing", "false")
        self.test_audio_btn.setToolTip("Preview live microphone & system audio levels without recording")
        self.test_audio_btn.clicked.connect(self._toggle_test_audio)
        btn_col.addWidget(self.test_audio_btn)

        audio_layout.addLayout(btn_col, 0, 3, 2, 1)
        audio_layout.setColumnStretch(1, 3)
        audio_layout.setColumnStretch(2, 2)
        root.addWidget(audio_card)

        # ── Session Controls Bar ────────────────────────────────────────────────
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(14, 10, 14, 10)
        ctrl_layout.setSpacing(10)

        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Meeting title (optional, used in folder & transcript header)...")
        ctrl_layout.addWidget(self.title_edit, 1)

        self.record_btn = QPushButton("Start Recording")
        self.record_btn.setObjectName("RecordButton")
        self.record_btn.setProperty("recording", "false")
        self.record_btn.clicked.connect(self._toggle_recording)
        ctrl_layout.addWidget(self.record_btn)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._toggle_pause)
        ctrl_layout.addWidget(self.pause_btn)

        self.timer_lbl = QLabel("00:00:00")
        self.timer_lbl.setObjectName("TimerLabel")
        ctrl_layout.addWidget(self.timer_lbl)

        self.stats_pill = StatusPill("0 segments", "neutral")
        ctrl_layout.addWidget(self.stats_pill)

        root.addWidget(ctrl_card)

        # ── Transcript Filter Bar ───────────────────────────────────────────────
        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter transcript text...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(lambda _: self._render_transcript())
        filter_row.addWidget(self.search_edit, 1)

        filter_row.addWidget(QLabel("Speaker:"))
        self.speaker_filter_combo = QComboBox()
        self._refresh_speaker_filter_options()
        self.speaker_filter_combo.currentIndexChanged.connect(lambda _: self._render_transcript())
        filter_row.addWidget(self.speaker_filter_combo)

        self.rename_speakers_btn = QPushButton("Rename Speakers")
        self.rename_speakers_btn.setEnabled(False)
        self.rename_speakers_btn.setToolTip("Assign names to detected speakers (e.g., Remote 1 -> Alex)")
        self.rename_speakers_btn.clicked.connect(self._open_rename_speakers)
        filter_row.addWidget(self.rename_speakers_btn)

        self.autoscroll_chk = QCheckBox("Auto-scroll")
        self.autoscroll_chk.setChecked(True)
        filter_row.addWidget(self.autoscroll_chk)

        root.addLayout(filter_row)

        # ── Transcript Display ──────────────────────────────────────────────────
        self.transcript_view = QTextBrowser()
        self.transcript_view.setObjectName("TranscriptView")
        self.transcript_view.setOpenExternalLinks(False)
        self.transcript_view.setPlaceholderText(
            "Select your Microphone and System / Meeting Audio output device above.\n"
            "Click 'Test Audio' to verify levels, then click 'Start Recording' to begin live transcription."
        )
        root.addWidget(self.transcript_view, 1)

        # ── Bottom Action Bar ───────────────────────────────────────────────────
        bottom = QHBoxLayout()
        bottom.setSpacing(10)

        self.copy_btn = QPushButton("Copy Transcript")
        self.copy_btn.clicked.connect(self._copy_transcript)
        bottom.addWidget(self.copy_btn)

        self.export_btn = QPushButton("Export All Formats")
        self.export_btn.setToolTip("Save transcript.md, .txt, .srt, and .json to the session folder")
        self.export_btn.clicked.connect(self._export_current_session)
        bottom.addWidget(self.export_btn)

        self.open_session_btn = QPushButton("Open Session Folder")
        self.open_session_btn.setEnabled(False)
        self.open_session_btn.clicked.connect(self._open_last_session_folder)
        bottom.addWidget(self.open_session_btn)

        self.polish_btn = QPushButton("Polish / Re-transcribe Full Audio")
        self.polish_btn.setEnabled(False)
        self.polish_btn.setToolTip(
            "Run a full-context Whisper pass on saved mic.wav and remote.wav after stopping"
        )
        self.polish_btn.clicked.connect(self._polish_session)
        bottom.addWidget(self.polish_btn)

        bottom.addStretch(1)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._clear_transcript)
        bottom.addWidget(self.clear_btn)

        root.addLayout(bottom)

        # ── Status Bar ──────────────────────────────────────────────────────────
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Keyboard shortcut Ctrl+R to start/stop recording
        toggle_action = QAction(self)
        toggle_action.setShortcut("Ctrl+R")
        toggle_action.triggered.connect(self._toggle_recording)
        self.addAction(toggle_action)

    def _init_gpu_badge(self) -> None:
        info = get_gpu_info()
        vram = f" ({info['vram_mb'] // 1024} GB)" if info.get("vram_mb") else ""
        if info.get("cuda_available"):
            self.gpu_pill.setText(f"{info['gpu_name']}{vram} • CUDA")
            self.gpu_pill.set_variant("success")
        elif info.get("mlx_available"):
            self.gpu_pill.setText(f"{info['gpu_name']}{vram} • MLX")
            self.gpu_pill.set_variant("success")
        else:
            self.gpu_pill.setText("CPU Mode")
            self.gpu_pill.set_variant("warning")

    def _refresh_speaker_filter_options(self) -> None:
        current = self.speaker_filter_combo.currentData() if hasattr(self, "speaker_filter_combo") else "all"
        self.speaker_filter_combo.blockSignals(True)
        self.speaker_filter_combo.clear()
        self.speaker_filter_combo.addItem("All Speakers", "all")

        seen: dict[str, tuple[str, str]] = {}
        for seg in self._segments:
            sid = seg.speaker_id or seg.channel
            if sid not in seen:
                seen[sid] = (seg.speaker, seg.channel)

        if not seen:
            self.speaker_filter_combo.addItem(f"{self._config.mic_label} (Mic)", "mic")
            self.speaker_filter_combo.addItem(f"{self._config.remote_label} (Remote)", "remote")
        else:
            # Sort mic first, then remote speakers in chronological/id order.
            ordered_ids = sorted(seen.keys(), key=lambda k: (0 if k == "mic" else 1, k))
            for sid in ordered_ids:
                label, _ch = seen[sid]
                self.speaker_filter_combo.addItem(label, sid)

        idx = self.speaker_filter_combo.findData(current)
        if idx >= 0:
            self.speaker_filter_combo.setCurrentIndex(idx)
        self.speaker_filter_combo.blockSignals(False)

        if hasattr(self, "rename_speakers_btn"):
            self.rename_speakers_btn.setEnabled(bool(self._segments))

    # ── Device Management ───────────────────────────────────────────────────────
    def populate_devices(self, mics: list[AudioDevice], loopbacks: list[AudioDevice]) -> None:
        """Populate microphone and loopback combo boxes (also used directly in tests)."""
        self._mics = list(mics)
        self._loopbacks = list(loopbacks)

        self.mic_combo.blockSignals(True)
        self.mic_combo.clear()
        for dev in self._mics:
            self.mic_combo.addItem(dev.display_name, dev.index)
        selected_mic = find_device_by_name(self._mics, self._config.mic_device_name)
        if selected_mic is not None:
            idx = self.mic_combo.findData(selected_mic.index)
            if idx >= 0:
                self.mic_combo.setCurrentIndex(idx)
        self.mic_combo.blockSignals(False)

        self.remote_combo.blockSignals(True)
        self.remote_combo.clear()
        for dev in self._loopbacks:
            self.remote_combo.addItem(dev.display_name, dev.index)
        selected_remote = find_device_by_name(self._loopbacks, self._config.loopback_device_name)
        if selected_remote is not None:
            idx = self.remote_combo.findData(selected_remote.index)
            if idx >= 0:
                self.remote_combo.setCurrentIndex(idx)
        self.remote_combo.blockSignals(False)

    @Slot()
    def refresh_devices(self) -> None:
        try:
            mics, loopbacks = list_audio_devices()
            self.populate_devices(mics, loopbacks)
            self.status_bar.showMessage(
                f"Detected {len(mics)} microphone(s) and {len(loopbacks)} speaker loopback device(s)."
            )
        except Exception as exc:
            self.status_bar.showMessage(f"Audio device scan failed: {exc}")

    def _current_mic_device(self) -> AudioDevice | None:
        if not self.mic_check.isChecked():
            return None
        idx = self.mic_combo.currentData()
        for d in self._mics:
            if d.index == idx:
                return d
        return self._mics[0] if self._mics else None

    def _current_remote_device(self) -> AudioDevice | None:
        if not self.remote_check.isChecked():
            return None
        idx = self.remote_combo.currentData()
        for d in self._loopbacks:
            if d.index == idx:
                return d
        return self._loopbacks[0] if self._loopbacks else None

    def _save_config(self) -> None:
        try:
            self._config.save(self._config_path)
        except OSError:
            pass

    @Slot()
    def _on_source_toggled(self) -> None:
        self._config.mic_enabled = self.mic_check.isChecked()
        self._config.remote_enabled = self.remote_check.isChecked()
        self._save_config()

    @Slot()
    def _on_mic_selected(self) -> None:
        idx = self.mic_combo.currentData()
        for d in self._mics:
            if d.index == idx:
                self._config.mic_device_name = d.name
                self._save_config()
                break

    @Slot()
    def _on_remote_selected(self) -> None:
        idx = self.remote_combo.currentData()
        for d in self._loopbacks:
            if d.index == idx:
                self._config.loopback_device_name = d.name
                self._save_config()
                break

    # ── Model & Settings ────────────────────────────────────────────────────────
    def _trigger_model_load(self) -> None:
        self._model_ready_flag = False
        self._worker.request_load_model(
            self._config.model_name,
            self._config.device,
            self._config.compute_type,
        )

    @Slot()
    def _on_model_changed(self) -> None:
        chosen = str(self.model_combo.currentData())
        if chosen == self._config.model_name:
            return
        if self._capture.is_running and self._capture.mode == "record":
            QMessageBox.information(
                self,
                "Recording in Progress",
                "Stop the current recording before switching Whisper models.",
            )
            self.model_combo.blockSignals(True)
            idx = self.model_combo.findData(self._config.model_name)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
            self.model_combo.blockSignals(False)
            return

        self._config.model_name = chosen
        self._save_config()
        self._trigger_model_load()

    @Slot()
    def _on_language_changed(self) -> None:
        self._config.language = str(self.lang_combo.currentData())
        self._save_config()
        self._worker.set_language(self._config.whisper_language)
        self.status_bar.showMessage(f"Language set to: {self.lang_combo.currentText()}")

    @Slot(str)
    def _on_model_loading(self, model_name: str) -> None:
        self._model_ready_flag = False
        self.gpu_pill.setText(f"Loading {model_name}...")
        self.gpu_pill.set_variant("warning")
        self.status_bar.showMessage(
            f"Loading Whisper '{model_name}' (first run downloads weights from Hugging Face)..."
        )

    @Slot(dict)
    def _on_model_ready(self, info: dict) -> None:
        self._model_ready_flag = True
        dev = info.get("device", "cpu").upper()
        ct = info.get("compute_type", "")
        gpu_name = info.get("gpu_name") or dev
        vram = f" ({info['vram_mb'] // 1024} GB)" if info.get("vram_mb") else ""

        if dev in ("CUDA", "MLX"):
            self.gpu_pill.setText(f"{gpu_name}{vram} • {info['model_name']} ({dev})")
            self.gpu_pill.set_variant("success")
        else:
            self.gpu_pill.setText(f"CPU ({ct}) • {info['model_name']}")
            self.gpu_pill.set_variant("warning")

        if info.get("fallback_reason"):
            self.status_bar.showMessage(
                f"Accelerator fallback to CPU: {info['fallback_reason']}"
            )
        else:
            self.status_bar.showMessage(
                f"Whisper '{info['model_name']}' ready on {dev} ({ct})."
            )

    @Slot(str)
    def _on_model_error(self, err: str) -> None:
        self._model_ready_flag = False
        self.gpu_pill.setText("Model Load Error")
        self.gpu_pill.set_variant("danger")
        self.status_bar.showMessage(f"Failed to load Whisper model: {err}")
        QMessageBox.critical(self, "Model Load Error", f"Could not load Whisper model:\n\n{err}")

    @Slot()
    def _open_settings(self) -> None:
        dlg = SettingsDialog(self._config, self)
        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            needs_reload = dlg.apply_to_config(self._config)
            self._save_config()
            self.mic_check.setText(f"Microphone ({self._config.mic_label})")
            self.remote_check.setText(f"System / Meeting Audio ({self._config.remote_label})")
            self._worker.configure_diarization(
                self._config.diarize_remote,
                self._config.remote_label,
                self._config.diarize_threshold,
                self._config.diarize_max_speakers,
            )
            self._refresh_speaker_filter_options()
            if needs_reload and not (self._capture.is_running and self._capture.mode == "record"):
                self._trigger_model_load()

    # ── Audio Capture & Recording ───────────────────────────────────────────────
    @Slot()
    def _toggle_test_audio(self) -> None:
        if self._capture.is_running and self._capture.mode == "record":
            return

        if self._capture.is_running and self._capture.mode == "monitor":
            self._capture.stop()
            self._set_test_button_state(False)
            self.status_bar.showMessage("Audio test stopped.")
            return

        mic_dev = self._current_mic_device()
        remote_dev = self._current_remote_device()
        try:
            self._capture.start(
                mode="monitor",
                mic_device=mic_dev,
                remote_device=remote_dev,
            )
            self._set_test_button_state(True)
            self.status_bar.showMessage("Testing live audio levels (not recording)...")
        except Exception as exc:
            QMessageBox.warning(self, "Audio Device Error", str(exc))

    def _set_test_button_state(self, active: bool) -> None:
        self.test_audio_btn.setText("Stop Test" if active else "Test Audio")
        self.test_audio_btn.setProperty("testing", "true" if active else "false")
        self.test_audio_btn.style().unpolish(self.test_audio_btn)
        self.test_audio_btn.style().polish(self.test_audio_btn)

    @Slot()
    def _toggle_recording(self) -> None:
        if self._capture.is_running and self._capture.mode == "record":
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        if self._is_polishing:
            QMessageBox.information(self, "Busy", "Wait for full-audio polishing to finish first.")
            return

        mic_dev = self._current_mic_device()
        remote_dev = self._current_remote_device()
        if mic_dev is None and remote_dev is None:
            QMessageBox.warning(
                self,
                "No Audio Source Selected",
                "Enable at least one Microphone or System / Meeting Audio source.",
            )
            return

        if not self._model_ready_flag:
            reply = QMessageBox.question(
                self,
                "Model Still Loading",
                "The Whisper GPU model is still loading. Start capturing audio now and transcribe once ready?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        if self._capture.is_running:
            self._capture.stop()
            self._set_test_button_state(False)

        self._segments.clear()
        self._interims.clear()
        self._speaker_names.clear()
        self._worker.reset_diarizer()
        self._refresh_speaker_filter_options()
        self._render_transcript()

        try:
            recorder = SessionRecorder(
                output_root=Path(self._config.output_dir),
                title=self.title_edit.text(),
                model_name=self._config.model_name,
                compute_type=self._config.compute_type,
                device=self._config.device,
                language=self._config.language,
                device_mic=mic_dev.name if mic_dev else "",
                device_remote=remote_dev.name if remote_dev else "",
                save_audio=self._config.save_audio,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Storage Error", f"Could not create session directory:\n{exc}")
            return

        self._recorder = recorder
        self._last_session_dir = recorder.session_dir
        self._last_session_info = recorder.session_info

        try:
            self._capture.start(
                mode="record",
                mic_device=mic_dev,
                remote_device=remote_dev,
                mic_label=self._config.mic_label,
                remote_label=self._config.remote_label,
                vad_threshold=self._config.vad_threshold,
                noise_gate_db=self._config.noise_gate_db,
                silence_duration_ms=self._config.silence_duration_ms,
                min_speech_ms=self._config.min_speech_ms,
                max_segment_sec=self._config.max_segment_sec,
                interim_captions=self._config.interim_captions,
                suppress_speaker_bleed=self._config.suppress_speaker_bleed,
                bleed_ratio_db=self._config.bleed_ratio_db,
            )
        except Exception as exc:
            recorder.close(0.0)
            self._recorder = None
            QMessageBox.critical(self, "Audio Capture Error", str(exc))
            return

        self._set_recording_ui(True)
        self._clock_timer.start()
        self.status_bar.showMessage(f"Recording to {recorder.session_dir}")

    def _stop_recording(self) -> None:
        self._clock_timer.stop()
        elapsed = self._capture.elapsed_sec
        self._capture.stop()
        self._interims.clear()

        if self._recorder is not None:
            info = self._recorder.close(duration_sec=elapsed)
            self._last_session_info = info
            self._last_session_dir = self._recorder.session_dir
            self._recorder = None
            export_session(self._last_session_dir, info, self._segments)
            self.open_session_btn.setEnabled(True)
            self._update_polish_button_state()
            self.status_bar.showMessage(f"Recording saved to {self._last_session_dir}")

        self._set_recording_ui(False)
        self._render_transcript()

    def _set_recording_ui(self, active: bool) -> None:
        self.record_btn.setText("Stop Recording" if active else "Start Recording")
        self.record_btn.setProperty("recording", "true" if active else "false")
        self.record_btn.style().unpolish(self.record_btn)
        self.record_btn.style().polish(self.record_btn)

        self.pause_btn.setEnabled(active)
        self.pause_btn.setText("Pause")
        self.test_audio_btn.setEnabled(not active)
        self.refresh_btn.setEnabled(not active)
        self.mic_combo.setEnabled(not active)
        self.remote_combo.setEnabled(not active)
        self.mic_check.setEnabled(not active)
        self.remote_check.setEnabled(not active)
        self.model_combo.setEnabled(not active)

        if active:
            self.polish_btn.setEnabled(False)
            self.timer_lbl.setText("00:00:00")
            self.stats_pill.setText("0 segments")
            self.stats_pill.set_variant("danger")
        else:
            self.stats_pill.set_variant("neutral")

    @Slot()
    def _toggle_pause(self) -> None:
        if not self._capture.is_running or self._capture.mode != "record":
            return
        if self._capture.is_paused:
            self._capture.resume()
            self.pause_btn.setText("Pause")
            self.stats_pill.set_variant("danger")
            self.status_bar.showMessage("Recording resumed.")
        else:
            self._capture.pause()
            self.pause_btn.setText("Resume")
            self.stats_pill.set_variant("warning")
            self.status_bar.showMessage("Recording paused.")

    def _on_audio_chunk_direct(self, channel: str, samples) -> None:
        """Called directly on AudioProcessorThread to write WAV audio with minimal latency."""
        rec = self._recorder
        if rec is not None:
            rec.write_audio(channel, samples)  # type: ignore[arg-type]

    @Slot(str, float)
    def _on_audio_level(self, channel: str, level: float) -> None:
        if channel == "mic":
            self.mic_meter.set_level(level)
        else:
            self.remote_meter.set_level(level)

    @Slot(object)
    def _on_utterance_captured(self, utterance: Utterance) -> None:
        self._worker.enqueue_utterance(utterance)

    @Slot(object)
    def _on_segment_ready(self, segment: TranscriptSegment) -> None:
        # Remove interim caption for this channel once finalized.
        self._interims.pop(segment.channel, None)
        self.add_segment(segment)

        if self._recorder is not None:
            self._recorder.append_segment(segment)
        elif self._last_session_dir is not None and self._last_session_info is not None:
            # Trailing utterance finished shortly after user clicked Stop: persist it too!
            try:
                jsonl_path = self._last_session_dir / "transcript.jsonl"
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    import json

                    fh.write(json.dumps(segment.to_dict(), ensure_ascii=False) + "\n")
                export_session(self._last_session_dir, self._last_session_info, self._segments)
            except Exception:
                pass

    def add_segment(self, segment: TranscriptSegment) -> None:
        """Insert a finalized TranscriptSegment chronologically and update the transcript view."""
        sid = segment.speaker_id or segment.channel
        if sid in self._speaker_names:
            segment.speaker = self._speaker_names[sid]
        self._segments.append(segment)
        self._segments = sort_segments(self._segments)
        self._refresh_speaker_filter_options()
        self._render_transcript()

    @Slot(object)
    def _on_interim_ready(self, segment: TranscriptSegment) -> None:
        if not (self._capture.is_running and self._capture.mode == "record"):
            return
        self.set_interim_segment(segment)

    def set_interim_segment(self, segment: TranscriptSegment) -> None:
        """Public helper (also used in tests) to display an interim live caption."""
        sid = segment.speaker_id or segment.channel
        if sid in self._speaker_names:
            segment.speaker = self._speaker_names[sid]
        self._interims[segment.channel] = segment
        self._render_transcript()

    @Slot(float, int)
    def _on_inference_stats(self, latency_sec: float, queue_depth: int) -> None:
        count = len(self._segments)
        q_suffix = f" • q:{queue_depth}" if queue_depth > 0 else ""
        self.stats_pill.setText(f"{count} seg • {latency_sec:.2f}s{q_suffix}")

    @Slot(str)
    def _on_status_note(self, msg: str) -> None:
        self.status_bar.showMessage(msg)

    @Slot(str)
    def _on_capture_error(self, err: str) -> None:
        self.status_bar.showMessage(err)

    @Slot()
    def _update_elapsed_clock(self) -> None:
        self.timer_lbl.setText(format_timestamp_hms(self._capture.elapsed_sec))

    # ── Transcript Rendering & Actions ──────────────────────────────────────────
    def _matches_speaker_filter(self, seg: TranscriptSegment, spk_filter: object) -> bool:
        if not spk_filter or spk_filter == "all":
            return True
        sid = seg.speaker_id or seg.channel
        if spk_filter == sid:
            return True
        if spk_filter == "remote" and seg.channel == "remote":
            return True
        return False

    def _filtered_segments(self) -> list[TranscriptSegment]:
        query = self.search_edit.text().strip().lower()
        spk_filter = self.speaker_filter_combo.currentData()
        out: list[TranscriptSegment] = []
        for seg in self._segments:
            if not self._matches_speaker_filter(seg, spk_filter):
                continue
            if query and query not in seg.text.lower() and query not in seg.speaker.lower():
                continue
            out.append(seg)
        return out

    def _render_transcript(self) -> None:
        scrollbar = self.transcript_view.verticalScrollBar()
        prev_scroll = scrollbar.value()
        at_bottom = prev_scroll >= (scrollbar.maximum() - 12)

        filtered = self._filtered_segments()
        spk_filter = self.speaker_filter_combo.currentData()
        query = self.search_edit.text().strip().lower()

        blocks: list[str] = [
            "<div style='font-family: Segoe UI, sans-serif; line-height: 1.55;'>"
        ]

        for seg in filtered:
            color = get_speaker_color(seg.channel, seg.speaker_id)
            ts = format_timestamp_hms(seg.start_sec)
            spk = html.escape(seg.speaker)
            txt = html.escape(seg.text)
            blocks.append(
                f"<div style='margin-bottom: 10px;'>"
                f"<span style='color:#64748B; font-family: Cascadia Mono, Consolas, monospace; font-size:12px;'>[{ts}]</span> "
                f"<span style='color:{color}; font-weight:700;'>{spk}:</span> "
                f"<span style='color:#F1F5F9;'>{txt}</span>"
                f"</div>"
            )

        # Render live interim captions at the bottom
        for ch in ("mic", "remote"):
            interim = self._interims.get(ch)
            if interim is None:
                continue
            if not self._matches_speaker_filter(interim, spk_filter):
                continue
            if query and query not in interim.text.lower() and query not in interim.speaker.lower():
                continue
            color = get_speaker_color(interim.channel, interim.speaker_id)
            ts = format_timestamp_hms(interim.start_sec)
            spk = html.escape(interim.speaker)
            txt = html.escape(interim.text)
            blocks.append(
                f"<div style='margin-bottom: 8px; opacity: 0.75;'>"
                f"<span style='color:#64748B; font-family: Cascadia Mono, Consolas, monospace; font-size:12px;'>[{ts}]</span> "
                f"<span style='color:{color}; font-weight:600; font-style:italic;'>{spk} (live):</span> "
                f"<span style='color:#94A3B8; font-style:italic;'>{txt}...</span>"
                f"</div>"
            )

        blocks.append("</div>")
        self.transcript_view.setHtml("".join(blocks))

        if self.autoscroll_chk.isChecked() and (at_bottom or not self._segments):
            cursor = self.transcript_view.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.transcript_view.setTextCursor(cursor)
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(min(prev_scroll, scrollbar.maximum()))

        if not (self._capture.is_running and self._capture.mode == "record"):
            self.stats_pill.setText(f"{len(self._segments)} segments")

    @Slot()
    def _copy_transcript(self) -> None:
        lines = [
            f"[{format_timestamp_hms(s.start_sec)}] {s.speaker}: {s.text}"
            for s in self._filtered_segments()
        ]
        text = "\n".join(lines)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.status_bar.showMessage(f"Copied {len(lines)} transcript line(s) to clipboard.")

    @Slot()
    def _export_current_session(self) -> None:
        if not self._segments and self._last_session_dir is None:
            self.status_bar.showMessage("Nothing to export yet.")
            return

        target_dir = self._last_session_dir or Path(self._config.output_dir)
        info = self._last_session_info or SessionInfo(
            session_id="manual_export",
            title=self.title_edit.text().strip() or "Meeting Transcript",
            started_at="",
            output_dir=target_dir,
            model_name=self._config.model_name,
            device_mic=self._config.mic_device_name,
            device_remote=self._config.loopback_device_name,
        )
        paths = export_session(target_dir, info, self._segments)
        self.status_bar.showMessage(
            f"Exported Markdown, TXT, SRT, and JSON to {paths['md'].parent}"
        )

    def _update_polish_button_state(self) -> None:
        has_wav = False
        if self._last_session_dir is not None:
            has_wav = (self._last_session_dir / "mic.wav").is_file() or (
                self._last_session_dir / "remote.wav"
            ).is_file()
        self.polish_btn.setEnabled(has_wav and not self._capture.is_running and not self._is_polishing)

    @Slot()
    def _polish_session(self) -> None:
        if self._last_session_dir is None or self._capture.is_running:
            return
        if not self._model_ready_flag:
            QMessageBox.information(self, "Model Loading", "Wait for the Whisper model to finish loading.")
            return

        mic_wav = self._last_session_dir / "mic.wav"
        remote_wav = self._last_session_dir / "remote.wav"
        if not mic_wav.is_file() and not remote_wav.is_file():
            QMessageBox.warning(self, "No Audio Files", "No saved mic.wav or remote.wav found for this session.")
            return

        self._is_polishing = True
        self.polish_btn.setEnabled(False)
        self.record_btn.setEnabled(False)
        self.status_bar.showMessage("Polishing full session audio with Whisper...")

        self._worker.request_retranscribe(
            mic_wav=mic_wav if mic_wav.is_file() else None,
            remote_wav=remote_wav if remote_wav.is_file() else None,
            mic_label=self._config.mic_label,
            remote_label=self._config.remote_label,
            language=self._config.whisper_language,
            custom_names=self._speaker_names,
        )

    @Slot(str, int)
    def _on_retranscribe_progress(self, message: str, pct: int) -> None:
        self.status_bar.showMessage(f"{message} ({pct}%)")

    @Slot(list)
    def _on_retranscribe_done(self, segments: list[TranscriptSegment]) -> None:
        self._is_polishing = False
        self.record_btn.setEnabled(True)
        self._update_polish_button_state()

        self._segments = sort_segments(segments)
        self._interims.clear()
        self._refresh_speaker_filter_options()
        self._render_transcript()

        if self._last_session_dir is not None and self._last_session_info is not None:
            paths = export_session(
                self._last_session_dir,
                self._last_session_info,
                self._segments,
                suffix="_polished",
            )
            self.status_bar.showMessage(
                f"Polished transcript ({len(self._segments)} segments) saved to {paths['md'].name}"
            )

    @Slot(str)
    def _on_retranscribe_error(self, err: str) -> None:
        self._is_polishing = False
        self.record_btn.setEnabled(True)
        self._update_polish_button_state()
        QMessageBox.warning(self, "Polish Failed", f"Re-transcription failed:\n{err}")

    @Slot()
    def _open_rename_speakers(self) -> None:
        if not self._segments:
            return
        counts: dict[str, int] = {}
        meta: dict[str, tuple[str, str]] = {}
        for seg in self._segments:
            sid = seg.speaker_id or seg.channel
            counts[sid] = counts.get(sid, 0) + 1
            meta[sid] = (seg.channel, seg.speaker)

        ordered_ids = sorted(meta.keys(), key=lambda k: (0 if k == "mic" else 1, k))
        rows = [(sid, meta[sid][0], meta[sid][1], counts[sid]) for sid in ordered_ids]

        dlg = SpeakerRenameDialog(rows, self)
        if dlg.exec() == SpeakerRenameDialog.DialogCode.Accepted:
            self.apply_speaker_renames(dlg.renamed_map())

    def apply_speaker_renames(self, mapping: dict[str, str]) -> None:
        """Rename detected speakers across current segments, interims, live diarizer, and exports."""
        cleaned = {k: v.strip() for k, v in mapping.items() if v.strip()}
        if not cleaned:
            return

        for spk_id, new_name in cleaned.items():
            self._speaker_names[spk_id] = new_name
            self._worker.rename_speaker(spk_id, new_name)

        for seg in self._segments:
            sid = seg.speaker_id or seg.channel
            if sid in cleaned:
                seg.speaker = cleaned[sid]

        for interim in self._interims.values():
            sid = interim.speaker_id or interim.channel
            if sid in cleaned:
                interim.speaker = cleaned[sid]

        self._refresh_speaker_filter_options()
        self._render_transcript()

        if (
            self._recorder is None
            and self._last_session_dir is not None
            and self._last_session_info is not None
        ):
            export_session(self._last_session_dir, self._last_session_info, self._segments)
        self.status_bar.showMessage("Updated speaker names.")

    @Slot()
    def _clear_transcript(self) -> None:
        if self._capture.is_running and self._capture.mode == "record":
            QMessageBox.information(
                self, "Recording Active", "Stop recording before clearing the transcript."
            )
            return
        self._segments.clear()
        self._interims.clear()
        self._speaker_names.clear()
        self._worker.reset_diarizer()
        self._refresh_speaker_filter_options()
        self._render_transcript()
        self.status_bar.showMessage("Transcript cleared.")

    def _open_folder(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    @Slot()
    def _open_output_root(self) -> None:
        self._open_folder(Path(self._config.output_dir))

    @Slot()
    def _open_last_session_folder(self) -> None:
        if self._last_session_dir is not None:
            self._open_folder(self._last_session_dir)

    def get_plain_text(self) -> str:
        """Helper returning formatted plain text for current segments."""
        info = self._last_session_info or SessionInfo(
            session_id="preview",
            title=self.title_edit.text().strip() or "Meeting Transcript",
            started_at="",
            output_dir=Path(self._config.output_dir),
            model_name=self._config.model_name,
            device_mic="",
            device_remote="",
        )
        return render_txt(info, self._segments)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._clock_timer.stop()
        if self._capture.is_running:
            if self._capture.mode == "record":
                self._stop_recording()
            else:
                self._capture.stop()

        self._save_config()
        self._worker.stop()
        self._worker_thread.quit()
        self._worker_thread.wait(5000)
        event.accept()
