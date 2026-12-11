"""Modern Windows 11 dark-mode stylesheet and color tokens."""

import sys
from pathlib import Path

MIC_ACCENT = "#3B82F6"      # Blue for You
REMOTE_ACCENT = "#10B981"   # Emerald for Remote 1 / fallback
REMOTE_SPEAKER_COLORS = [
    "#10B981",  # Emerald (Remote 1)
    "#A855F7",  # Purple (Remote 2)
    "#F59E0B",  # Amber (Remote 3)
    "#F43F5E",  # Rose (Remote 4)
    "#06B6D4",  # Cyan (Remote 5)
    "#F97316",  # Orange (Remote 6)
    "#84CC16",  # Lime (Remote 7)
    "#EC4899",  # Pink (Remote 8)
]


def get_speaker_color(channel: str, speaker_id: str = "") -> str:
    """Return a consistent accent hex color for a mic or diarized remote speaker."""
    if channel == "mic":
        return MIC_ACCENT
    if speaker_id.startswith("remote_"):
        try:
            idx = max(0, int(speaker_id.split("_", 1)[1]) - 1)
            return REMOTE_SPEAKER_COLORS[idx % len(REMOTE_SPEAKER_COLORS)]
        except ValueError:
            pass
    return REMOTE_ACCENT


def get_app_icon_path() -> Path | None:
    """Locate app icon (icon.ico on Windows, icon.png on macOS/Linux) in checkout or bundle."""
    names = ("icon.ico", "icon.png") if sys.platform == "win32" else ("icon.png", "icon.ico")
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "assets")
    # Source checkout: <repo>/src/local_transcriber/ui/theme.py -> parents[3] == <repo>
    roots.append(Path(__file__).resolve().parents[3] / "assets")
    exe_dir = Path(sys.executable).resolve().parent
    roots.extend([exe_dir / "assets", exe_dir.parent / "Resources" / "assets"])
    for root in roots:
        for name in names:
            p = root / name
            if p.is_file():
                return p
    return None
DANGER_ACCENT = "#EF4444"   # Red for recording / stop
WARN_ACCENT = "#F59E0B"     # Amber for loading / paused
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
BG_WINDOW = "#12151C"
BG_CARD = "#1B202B"
BG_INPUT = "#0F131A"
BORDER_COLOR = "#2A3142"

APP_STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QWidget {{
    color: {TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
}}

QFrame#Card {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_COLOR};
    border-radius: 10px;
}}

QLabel#AppTitle {{
    font-size: 18px;
    font-weight: 700;
    color: #FFFFFF;
}}

QLabel#SectionLabel {{
    font-size: 12px;
    font-weight: 600;
    color: {TEXT_MUTED};
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

QLabel#TimerLabel {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 18px;
    font-weight: 700;
    color: #FFFFFF;
    padding: 4px 10px;
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_COLOR};
    border-radius: 6px;
}}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_COLOR};
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 20px;
}}

QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: #3E4A63;
}}

QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {MIC_ACCENT};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_COLOR};
    selection-background-color: #2563EB;
}}

QPushButton {{
    background-color: #232A38;
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_COLOR};
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #2C3547;
    border-color: #3E4A63;
}}

QPushButton:pressed {{
    background-color: #1D2330;
}}

QPushButton:disabled {{
    background-color: #171B24;
    color: #556076;
    border-color: #202634;
}}

QPushButton#RecordButton {{
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
    padding: 8px 18px;
    font-size: 13px;
}}

QPushButton#RecordButton:hover {{
    background-color: #1D4ED8;
}}

QPushButton#RecordButton[recording="true"] {{
    background-color: #DC2626;
    border-color: #EF4444;
}}

QPushButton#RecordButton[recording="true"]:hover {{
    background-color: #B91C1C;
}}

QPushButton#TestAudioButton[testing="true"] {{
    background-color: #065F46;
    border-color: #10B981;
    color: #ECFDF5;
}}

QCheckBox {{
    spacing: 8px;
    font-weight: 500;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: {BG_INPUT};
}}

QCheckBox::indicator:checked {{
    background-color: #2563EB;
    border-color: #3B82F6;
}}

QTextBrowser#TranscriptView {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_COLOR};
    border-radius: 10px;
    padding: 12px;
    font-size: 14px;
    selection-background-color: #2563EB;
}}

QScrollBar:vertical {{
    background: {BG_INPUT};
    width: 10px;
    margin: 2px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical {{
    background: #333C4F;
    min-height: 28px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: #475569;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QStatusBar {{
    background-color: #0E1117;
    color: {TEXT_MUTED};
    border-top: 1px solid {BORDER_COLOR};
}}
"""
