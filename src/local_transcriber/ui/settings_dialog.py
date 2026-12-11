"""Settings dialog for audio segmentation, Whisper compute options, and storage."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from local_transcriber.config import AVAILABLE_COMPUTE_TYPES, AppConfig


class SettingsDialog(QDialog):
    """Modal configuration editor for LocalTranscriber."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LocalTranscriber Settings")
        self.setMinimumWidth(500)
        self._config = config

        root = QVBoxLayout(self)
        root.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(10)

        # Output folder picker
        dir_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(config.output_dir)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.output_dir_edit, 1)
        dir_row.addWidget(browse_btn)
        form.addRow("Output Folder:", dir_row)

        # Speaker labels
        self.mic_label_edit = QLineEdit(config.mic_label)
        self.remote_label_edit = QLineEdit(config.remote_label)
        form.addRow("Microphone Label:", self.mic_label_edit)
        form.addRow("Remote Audio Label:", self.remote_label_edit)

        # Whisper compute precision
        self.compute_combo = QComboBox()
        for ct in AVAILABLE_COMPUTE_TYPES:
            self.compute_combo.addItem(ct, ct)
        idx = self.compute_combo.findData(config.compute_type)
        if idx >= 0:
            self.compute_combo.setCurrentIndex(idx)
        form.addRow("GPU Compute Type:", self.compute_combo)

        # VAD segmentation tuning
        self.silence_spin = QSpinBox()
        self.silence_spin.setRange(250, 3000)
        self.silence_spin.setSingleStep(50)
        self.silence_spin.setSuffix(" ms")
        self.silence_spin.setValue(config.silence_duration_ms)
        form.addRow("Pause to Finalize Utterance:", self.silence_spin)

        self.max_seg_spin = QDoubleSpinBox()
        self.max_seg_spin.setRange(5.0, 30.0)
        self.max_seg_spin.setSingleStep(1.0)
        self.max_seg_spin.setSuffix(" sec")
        self.max_seg_spin.setValue(config.max_segment_sec)
        form.addRow("Max Segment Length:", self.max_seg_spin)

        self.vad_thresh_spin = QDoubleSpinBox()
        self.vad_thresh_spin.setRange(0.15, 0.85)
        self.vad_thresh_spin.setSingleStep(0.05)
        self.vad_thresh_spin.setDecimals(2)
        self.vad_thresh_spin.setValue(config.vad_threshold)
        form.addRow("Speech Detection Threshold:", self.vad_thresh_spin)

        self.noise_gate_spin = QDoubleSpinBox()
        self.noise_gate_spin.setRange(-65.0, -20.0)
        self.noise_gate_spin.setSingleStep(1.0)
        self.noise_gate_spin.setDecimals(0)
        self.noise_gate_spin.setSuffix(" dB")
        self.noise_gate_spin.setValue(config.noise_gate_db)
        self.noise_gate_spin.setToolTip(
            "Audio quieter than this RMS level is ignored as background noise. "
            "Raise toward -35 dB if fan or room noise triggers false speech."
        )
        form.addRow("Noise Gate (Min Volume):", self.noise_gate_spin)

        self.max_speakers_spin = QSpinBox()
        self.max_speakers_spin.setRange(2, 16)
        self.max_speakers_spin.setValue(config.diarize_max_speakers)
        form.addRow("Max Remote Speakers:", self.max_speakers_spin)

        self.diarize_thresh_spin = QDoubleSpinBox()
        self.diarize_thresh_spin.setRange(0.30, 0.85)
        self.diarize_thresh_spin.setSingleStep(0.05)
        self.diarize_thresh_spin.setDecimals(2)
        self.diarize_thresh_spin.setValue(config.diarize_threshold)
        self.diarize_thresh_spin.setToolTip(
            "Higher values separate similar voices more aggressively; lower values merge voices more easily."
        )
        form.addRow("Speaker Match Threshold:", self.diarize_thresh_spin)

        root.addLayout(form)

        # Feature toggles
        self.diarize_chk = QCheckBox("Identify multiple remote speakers (Diarization)")
        self.diarize_chk.setChecked(config.diarize_remote)
        root.addWidget(self.diarize_chk)

        self.interim_chk = QCheckBox("Show live interim captions while someone is speaking")
        self.interim_chk.setChecked(config.interim_captions)
        root.addWidget(self.interim_chk)

        self.save_audio_chk = QCheckBox("Save mic.wav, remote.wav, and mixed.wav recordings")
        self.save_audio_chk.setChecked(config.save_audio)
        root.addWidget(self.save_audio_chk)

        self.bleed_chk = QCheckBox(
            "Suppress loudspeaker bleed into mic (enable only if using open speakers instead of headphones)"
        )
        self.bleed_chk.setChecked(config.suppress_speaker_bleed)
        self.bleed_chk.setToolTip(
            "When meeting or media audio plays through physical speakers rather than headphones, the mic can pick up "
            "remote voices. Enabling this attenuates mic triggers when system audio is much louder."
        )
        root.addWidget(self.bleed_chk)

        note = QLabel(
            "Note: Changing GPU Compute Type reloads the Whisper model when you click OK (if idle)."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #94A3B8; font-size: 11px;")
        root.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Recordings & Transcripts Folder", self.output_dir_edit.text()
        )
        if chosen:
            self.output_dir_edit.setText(chosen)

    def apply_to_config(self, config: AppConfig) -> bool:
        """Apply edited fields to `config`. Returns True if Whisper model reload is required."""
        old_compute = config.compute_type
        config.output_dir = self.output_dir_edit.text().strip() or config.output_dir
        config.mic_label = self.mic_label_edit.text().strip() or "You"
        config.remote_label = self.remote_label_edit.text().strip() or "Remote"
        config.compute_type = str(self.compute_combo.currentData())
        config.silence_duration_ms = int(self.silence_spin.value())
        config.max_segment_sec = float(self.max_seg_spin.value())
        config.vad_threshold = float(self.vad_thresh_spin.value())
        config.noise_gate_db = float(self.noise_gate_spin.value())
        config.diarize_remote = self.diarize_chk.isChecked()
        config.diarize_max_speakers = int(self.max_speakers_spin.value())
        config.diarize_threshold = float(self.diarize_thresh_spin.value())
        config.interim_captions = self.interim_chk.isChecked()
        config.save_audio = self.save_audio_chk.isChecked()
        config.suppress_speaker_bleed = self.bleed_chk.isChecked()
        return config.compute_type != old_compute
