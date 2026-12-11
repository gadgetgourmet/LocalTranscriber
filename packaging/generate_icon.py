"""Generate assets/icon.png and multi-size Windows assets/icon.ico using PySide6."""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPen  # noqa: E402


def render_icon(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_RGBA8888)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    pad = size * 0.06
    rect = QRectF(pad, pad, size - 2 * pad, size - 2 * pad)
    radius = size * 0.22

    bg = QLinearGradient(0, 0, size, size)
    bg.setColorAt(0.0, QColor("#182032"))
    bg.setColorAt(1.0, QColor("#0B101B"))
    p.setBrush(bg)
    p.setPen(QPen(QColor("#2F3D57"), max(1.0, size * 0.025)))
    p.drawRoundedRect(rect, radius, radius)

    # Bidirectional waveform bars: blue (local mic) on left, emerald (remote Zoom) on right
    bars = [
        (0.24, 0.24, "#3B82F6"),
        (0.37, 0.46, "#3B82F6"),
        (0.50, 0.62, "#60A5FA"),
        (0.63, 0.48, "#10B981"),
        (0.76, 0.28, "#34D399"),
    ]
    bar_w = max(2.0, size * 0.075)
    p.setPen(Qt.PenStyle.NoPen)
    for x_frac, h_frac, hex_color in bars:
        cx = size * x_frac
        bh = size * h_frac
        bx = cx - (bar_w / 2.0)
        by = (size - bh) / 2.0
        p.setBrush(QColor(hex_color))
        p.drawRoundedRect(QRectF(bx, by, bar_w, bh), bar_w / 2.0, bar_w / 2.0)

    p.end()
    return img


def qimage_to_png_bytes(img: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def write_ico(path: Path, sizes: list[int]) -> None:
    frames = [(sz, qimage_to_png_bytes(render_icon(sz))) for sz in sizes]
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries = bytearray()
    payload = bytearray()
    for sz, png in frames:
        dim = 0 if sz >= 256 else sz
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset))
        payload.extend(png)
        offset += len(png)
    path.write_bytes(header + bytes(entries) + bytes(payload))


def main() -> None:
    _app = QGuiApplication([])
    root = Path(__file__).resolve().parents[1]
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    render_icon(256).save(str(assets / "icon.png"), "PNG")
    write_ico(assets / "icon.ico", [16, 32, 48, 64, 128, 256])
    print("Generated:", assets / "icon.png", "and", assets / "icon.ico")


if __name__ == "__main__":
    main()
