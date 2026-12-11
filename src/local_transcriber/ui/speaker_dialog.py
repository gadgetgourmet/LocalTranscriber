"""Dialog for renaming detected speakers (e.g., Remote 1 -> Alex) across a session."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from local_transcriber.ui.theme import get_speaker_color


class SpeakerRenameDialog(QDialog):
    """Modal editor allowing the user to assign real names to diarized speakers."""

    def __init__(
        self,
        speakers: list[tuple[str, str, str, int]],
        parent: QWidget | None = None,
    ) -> None:
        """Initialize dialog with `(speaker_id, channel, current_name, segment_count)` tuples."""
        super().__init__(parent)
        self.setWindowTitle("Rename Speakers")
        self.setMinimumWidth(440)
        self._edits: dict[str, QLineEdit] = {}

        root = QVBoxLayout(self)
        root.setSpacing(12)

        intro = QLabel(
            "Assign names to detected speakers. Changes update the transcript and exported files."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #94A3B8;")
        root.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        for row, (spk_id, channel, current_name, count) in enumerate(speakers):
            color = get_speaker_color(channel, spk_id)
            dot = QLabel()
            dot.setFixedSize(12, 12)
            dot.setStyleSheet(f"background-color: {color}; border-radius: 6px;")

            meta = QLabel(f"{current_name} ({count} seg)")
            meta.setStyleSheet("color: #CBD5E1; font-weight: 600;")

            edit = QLineEdit(current_name)
            edit.setPlaceholderText(f"Name for {current_name}")
            self._edits[spk_id] = edit

            grid.addWidget(dot, row, 0)
            grid.addWidget(meta, row, 1)
            grid.addWidget(edit, row, 2)

        grid.setColumnStretch(2, 1)
        root.addLayout(grid)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def renamed_map(self) -> dict[str, str]:
        """Return `{speaker_id: new_name}` for all non-empty entries."""
        out: dict[str, str] = {}
        for spk_id, edit in self._edits.items():
            val = edit.text().strip()
            if val:
                out[spk_id] = val
        return out
