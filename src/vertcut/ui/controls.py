"""Небольшие составные элементы управления."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QPushButton

from ..theme import ACCENT_TEXT


class PlayButton(QPushButton):
    """Круглая жёлтая кнопка с нарисованным треугольником/паузой (без зависимости от шрифтовых значков)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("play")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Воспроизвести / пауза (Пробел)")
        self.setFixedSize(40, 40)
        self._playing = False

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        self.setToolTip("Пауза (Пробел)" if self._playing else "Воспроизвести (Пробел)")
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT_TEXT))
        cx, cy = self.width() / 2.0, self.height() / 2.0
        if self._playing:
            bar_w, bar_h, gap = 4.0, 14.0, 4.0
            painter.drawRoundedRect(QRectF(cx - gap / 2 - bar_w, cy - bar_h / 2, bar_w, bar_h), 1.2, 1.2)
            painter.drawRoundedRect(QRectF(cx + gap / 2, cy - bar_h / 2, bar_w, bar_h), 1.2, 1.2)
        else:
            path = QPainterPath()
            path.moveTo(cx - 4.0, cy - 7.0)
            path.lineTo(cx + 7.0, cy)
            path.lineTo(cx - 4.0, cy + 7.0)
            path.closeSubpath()
            painter.drawPath(path)
        painter.end()
