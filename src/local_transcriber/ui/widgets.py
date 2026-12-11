"""Custom PySide6 widgets for VU level metering and status pills."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPaintEvent
from PySide6.QtWidgets import QLabel, QWidget


class LevelMeter(QWidget):
    """Smooth horizontal audio VU meter with peak hold indicator."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = 0.0
        self._peak = 0.0
        self._peak_ts = 0.0
        self.setMinimumWidth(140)
        self.setFixedHeight(16)

    def set_level(self, level: float) -> None:
        """Update normalized level in [0.0, 1.0]."""
        clamped = max(0.0, min(1.0, float(level)))
        now = time.monotonic()

        # Smooth decay for visual stability.
        if clamped >= self._level:
            self._level = clamped
        else:
            self._level = max(clamped, self._level * 0.78)

        if clamped >= self._peak or (now - self._peak_ts) > 1.0:
            self._peak = max(clamped, self._peak * 0.85 if clamped < self._peak else clamped)
            if clamped >= self._peak:
                self._peak_ts = now

        self.update()

    def reset(self) -> None:
        self._level = 0.0
        self._peak = 0.0
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(1, 2, -1, -2)
        painter.setPen(QColor("#2A3142"))
        painter.setBrush(QColor("#0B0E14"))
        painter.drawRoundedRect(rect, 4, 4)

        inner = rect.adjusted(2, 2, -2, -2)
        if inner.width() <= 0 or inner.height() <= 0:
            return

        if self._level > 0.005:
            fill_w = max(3, int(inner.width() * self._level))
            fill_rect = inner.adjusted(0, 0, -(inner.width() - fill_w), 0)

            grad = QLinearGradient(inner.left(), 0, inner.right(), 0)
            grad.setColorAt(0.0, QColor("#10B981"))
            grad.setColorAt(0.65, QColor("#22C55E"))
            grad.setColorAt(0.85, QColor("#F59E0B"))
            grad.setColorAt(1.0, QColor("#EF4444"))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawRoundedRect(fill_rect, 2, 2)

        if self._peak > 0.02:
            peak_x = inner.left() + int((inner.width() - 2) * self._peak)
            painter.setPen(QColor("#F8FAFC"))
            painter.drawLine(peak_x, inner.top(), peak_x, inner.bottom())


class StatusPill(QLabel):
    """Compact colored badge for GPU, recording, and worker states."""

    _VARIANTS = {
        "neutral": ("#1E293B", "#334155", "#CBD5E1"),
        "success": ("#064E3B", "#059669", "#A7F3D0"),
        "warning": ("#451A03", "#D97706", "#FDE68A"),
        "danger": ("#450A0A", "#DC2626", "#FECACA"),
        "info": ("#172554", "#2563EB", "#BFDBFE"),
    }

    def __init__(self, text: str = "", variant: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_variant(variant)

    def set_variant(self, variant: str) -> None:
        bg, border, fg = self._VARIANTS.get(variant, self._VARIANTS["neutral"])
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 11px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
        )
