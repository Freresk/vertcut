"""Вертикальное превью 9:16 с живым субтитром, который можно перетаскивать."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget

from ..paths import FONTS_DIR
from ..project import Project, SubtitleStyle
from ..theme import ACCENT, MUTED, PANEL, PANEL_ALT, TEXT, rgba

_FONT_READY = False
_CAPTION_FAMILY = "Montserrat"


def ensure_caption_fonts() -> None:
    """Зарегистрировать Montserrat для Qt-превью."""
    global _FONT_READY, _CAPTION_FAMILY
    if _FONT_READY:
        return
    _FONT_READY = True
    font_file = FONTS_DIR / "Montserrat-ExtraBold.ttf"
    if font_file.exists():
        fid = QFontDatabase.addApplicationFont(str(font_file))
        if fid >= 0:
            families = QFontDatabase.applicationFontFamilies(fid)
            if families:
                _CAPTION_FAMILY = families[0]


@dataclass
class _CaptionGeometry:
    font: QFont
    lines: list[list[tuple[str, int]]]
    line_heights: float
    top: float
    center_x: float
    block_rect: QRectF
    hit_rect: QRectF
    font_px: float
    outline_px: float
    shadow_px: float


class PreviewWidget(QWidget):
    """Панель предпросмотра. Рисует кадр и субтитр; субтитр можно двигать мышью."""

    captionEditStarted = Signal()
    captionMoved = Signal(float, float)
    captionEditFinished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(220, 300)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy(), self.sizePolicy().verticalPolicy())
        ensure_caption_fonts()
        self.project: Project | None = None
        self._frame: QImage | None = None
        self._frame_time: float = -1.0
        self._time: float = 0.0
        self._dragging = False
        self._drag_offset = QPointF()
        self._hover_caption = False
        self._loading = False
        self._message = ""
        self._video_rect = QRectF()
        self.setToolTip("Субтитр можно перетаскивать мышью прямо по превью")

    def set_project(self, project: Project | None) -> None:
        self.project = project

    def set_frame(self, image: QImage | None, frame_time: float | None = None, loading: bool = False) -> None:
        self._frame = image
        if frame_time is not None:
            self._frame_time = frame_time
        self._loading = loading
        self.update()

    def set_time(self, time: float) -> None:
        self._time = max(0.0, float(time))
        self.update()

    def clear_frame(self, message: str = "") -> None:
        self._frame = None
        self._message = message
        self._loading = False
        self.update()

    # ---------------- геометрия ----------------
    def _calc_video_rect(self) -> QRectF:
        aspect = 9.0 / 16.0
        if self.project:
            aspect = float(self.project.width) / max(1, self.project.height)
        margin_x, margin_y = 18.0, 10.0
        avail = QRectF(self.rect()).adjusted(margin_x, margin_y, -margin_x, -margin_y)
        if avail.width() <= 0 or avail.height() <= 0:
            return QRectF()
        h = avail.height()
        w = h * aspect
        if w > avail.width():
            w = avail.width()
            h = w / aspect
        x = avail.left() + (avail.width() - w) / 2.0
        y = avail.top() + (avail.height() - h) / 2.0
        return QRectF(x, y, w, h)

    def video_rect(self) -> QRectF:
        return self._calc_video_rect()

    def caption_geometry(self) -> _CaptionGeometry | None:
        project = self.project
        if project is None or self._video_rect.isEmpty():
            return None
        state = project.active_caption(self._time)
        if not state:
            return None
        caption = state["caption"]
        style: SubtitleStyle = project.subtitle_style
        words = caption.get("words") or []
        if words:
            tokens = [str(w.get("text", "")).strip() for w in words]
        else:
            tokens = str(caption.get("text", "")).split()
        tokens = [t for t in tokens if t]
        if not tokens:
            return None
        display_tokens = [t.upper() for t in tokens] if style.uppercase else list(tokens)
        # Те же переносы по пиксельной ширине, что и в ASS-экспорте.
        try:
            from ..subtitles import wrap_caption_tokens

            groups = wrap_caption_tokens(display_tokens, style)
        except Exception:  # noqa: BLE001
            groups = []
            current: list[int] = []
            for index, token in enumerate(display_tokens):
                candidate = " ".join(display_tokens[i] for i in [*current, index])
                if current and (len(current) >= max(1, style.max_words) or len(candidate) > max(8, style.max_chars)):
                    groups.append(current)
                    current = []
                current.append(index)
            if current:
                groups.append(current)
        lines: list[list[tuple[str, int]]] = [
            [(display_tokens[i], i) for i in group] for group in groups
        ]
        if not lines:
            return None
        rect = self._calc_video_rect()
        font_px = max(12.0, style.font_size * rect.width() / 1080.0)
        font = QFont(_CAPTION_FAMILY)
        font.setWeight(QFont.Weight.ExtraBold)
        font.setPixelSize(max(8, int(round(font_px))))
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        metrics = QFontMetricsF(font)
        line_heights = (metrics.ascent() + metrics.descent()) * 1.08
        total_h = line_heights * len(lines)
        center_x = rect.left() + style.position_x * rect.width()
        center_y = rect.top() + style.position_y * rect.height()
        top = center_y - total_h / 2.0
        space_width = metrics.horizontalAdvance(" ")
        max_line_width = 0.0
        for line in lines:
            widths = [metrics.horizontalAdvance(tok) for tok, _ in line]
            max_line_width = max(max_line_width, sum(widths) + space_width * max(0, len(line) - 1))
        block_rect = QRectF(center_x - max_line_width / 2.0, top, max_line_width, total_h)
        pad = max(8.0, font_px * 0.28)
        hit_rect = block_rect.adjusted(-pad, -pad * 0.55, pad, pad * 0.55)
        hit_rect = hit_rect.intersected(rect.adjusted(-8, -4, 8, 4))
        outline_px = max(1.2, style.outline_width * rect.width() / 1080.0)
        shadow_px = max(0.8, style.shadow * rect.width() / 1080.0)
        return _CaptionGeometry(
            font=font,
            lines=lines,
            line_heights=line_heights,
            top=top,
            center_x=center_x,
            block_rect=block_rect,
            hit_rect=hit_rect,
            font_px=font_px,
            outline_px=outline_px,
            shadow_px=shadow_px,
        )

    # ---------------- отрисовка ----------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        rect = self._calc_video_rect()
        self._video_rect = rect
        if rect.isEmpty():
            return
        # Мягкая тень под «телефоном».
        for spread, alpha in ((10, 20), (6, 36), (2, 60)):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(rect.adjusted(-spread, -spread + 4, spread, spread + 6), 22 + spread, 22 + spread)

        clip = QPainterPath()
        clip.addRoundedRect(rect, 18, 18)
        painter.save()
        painter.setClipPath(clip)
        if self._frame is not None and not self._frame.isNull():
            painter.drawImage(rect, self._frame)
            # лёгкое затемнение низа, чтобы субтитр всегда читался
            grad = QLinearGradient(rect.left(), rect.bottom() - rect.height() * 0.32, rect.left(), rect.bottom())
            grad.setColorAt(0.0, QColor(0, 0, 0, 0))
            grad.setColorAt(1.0, QColor(0, 0, 0, 55))
            painter.fillRect(QRectF(rect.left(), rect.bottom() - rect.height() * 0.32, rect.width(), rect.height() * 0.32), grad)
        else:
            self._paint_placeholder(painter, rect)
        self._paint_caption(painter, rect)
        painter.restore()

        # Рамка «телефона».
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(rgba(ACCENT, 0.95) if self._dragging else QColor("#2A354B"), 2.0 if self._dragging else 1.2)
        painter.setPen(pen)
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 18, 18)

        # Маленький бейдж формата.
        badge = QRectF(rect.left() + 10, rect.top() + 10, 48, 22)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(6, 8, 13, 155))
        painter.drawRoundedRect(badge, 7, 7)
        badge_font = QFont("Segoe UI", 8)
        badge_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(badge_font)
        painter.setPen(QColor("#E9EDF7"))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "9:16")

    def _paint_placeholder(self, painter: QPainter, rect: QRectF) -> None:
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor("#131B2C"))
        grad.setColorAt(0.55, QColor("#0C1220"))
        grad.setColorAt(1.0, QColor("#1B1630"))
        painter.fillRect(rect, grad)
        # Декоративная сетка
        painter.setPen(QPen(QColor(255, 255, 255, 9), 1))
        step = max(28.0, rect.width() / 8.0)
        x = rect.left() + step
        while x < rect.right():
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            x += step
        y = rect.top() + step
        while y < rect.bottom():
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            y += step
        cx, cy = rect.center().x(), rect.center().y()
        r = min(rect.width() * 0.15, 36.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(rgba(ACCENT, 0.14))
        painter.drawEllipse(QPointF(cx, cy - 14), r, r)
        play = QPainterPath()
        play.moveTo(cx - r * 0.28, cy - 14 - r * 0.4)
        play.lineTo(cx - r * 0.28, cy - 14 + r * 0.4)
        play.lineTo(cx + r * 0.48, cy - 14)
        play.closeSubpath()
        painter.setBrush(QColor(ACCENT))
        painter.drawPath(play)
        title_font = QFont("Segoe UI", 13)
        title_font.setWeight(QFont.Weight.Bold)
        painter.setFont(title_font)
        painter.setPen(QColor(TEXT))
        if self._loading:
            text = "Загрузка кадра…"
        elif self.project and self.project.video_clips:
            text = "Кадр недоступен"
        else:
            text = "Добавьте видео"
        painter.drawText(QRectF(rect.left(), cy + r + 4, rect.width(), 26), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, text)
        hint_font = QFont("Segoe UI", 9)
        painter.setFont(hint_font)
        painter.setPen(QColor(MUTED))
        hint = "Вертикальный формат 9:16" if not (self.project and self.project.video_clips) else "Проверьте исходный файл"
        painter.drawText(QRectF(rect.left(), cy + r + 30, rect.width(), 22), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, hint)

    def _paint_caption(self, painter: QPainter, rect: QRectF) -> None:
        geo = self.caption_geometry()
        if geo is None or self.project is None:
            return
        style = self.project.subtitle_style
        state = self.project.active_caption(self._time)
        active = state["active_word"] if state else -1
        metrics = QFontMetricsF(geo.font)
        space_width = metrics.horizontalAdvance(" ")
        painter.setFont(geo.font)
        text_color = QColor(style.text_color)
        hi_color = QColor(style.highlight_color)
        outline_color = QColor(style.outline_color)

        for line_index, line in enumerate(geo.lines):
            widths = [metrics.horizontalAdvance(tok) for tok, _ in line]
            line_width = sum(widths) + space_width * max(0, len(line) - 1)
            x = geo.center_x - line_width / 2.0
            baseline = geo.top + line_index * geo.line_heights + metrics.ascent()
            for (token, word_index), width in zip(line, widths):
                path = QPainterPath()
                path.addText(QPointF(x, baseline), geo.font, token)
                if style.shadow > 0:
                    painter.fillPath(path.translated(geo.shadow_px, geo.shadow_px), QColor(0, 0, 0, 185))
                if style.outline_width > 0:
                    pen = QPen(outline_color, geo.outline_px, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                    painter.strokePath(path, pen)
                painter.fillPath(path, hi_color if word_index == active else text_color)
                x += width + space_width

        # Рамка выделения, пока пользователь двигает субтитр.
        if self._dragging or self._hover_caption:
            pen = QPen(rgba(ACCENT, 0.95 if self._dragging else 0.5), 1.4, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(geo.hit_rect.adjusted(2, 1, -2, -1), 8, 8)
            if self._dragging:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(ACCENT))
                for cx in (geo.hit_rect.left(), geo.hit_rect.right()):
                    for cy in (geo.hit_rect.top(), geo.hit_rect.bottom()):
                        painter.drawEllipse(QPointF(cx, cy), 3.4, 3.4)

    # ---------------- мышь ----------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            geo = self.caption_geometry()
            if geo is not None and geo.hit_rect.contains(event.position()):
                self._dragging = True
                self._drag_offset = QPointF(geo.center_x - event.position().x(), (geo.top + geo.block_rect.height() / 2.0) - event.position().y())
                self._hover_caption = True
                self.captionEditStarted.emit()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        project = self.project
        if project is None:
            super().mouseMoveEvent(event)
            return
        if self._dragging:
            rect = self._calc_video_rect()
            if rect.width() > 0 and rect.height() > 0:
                cx = event.position().x() + self._drag_offset.x()
                cy = event.position().y() + self._drag_offset.y()
                nx = max(0.04, min(0.96, (cx - rect.left()) / rect.width()))
                ny = max(0.04, min(0.96, (cy - rect.top()) / rect.height()))
                style = project.subtitle_style
                if abs(nx - style.position_x) > 1e-4 or abs(ny - style.position_y) > 1e-4:
                    style.position_x = nx
                    style.position_y = ny
                    self.captionMoved.emit(nx, ny)
                    self.update()
            event.accept()
            return
        geo = self.caption_geometry()
        hover = bool(geo is not None and geo.hit_rect.contains(event.position()))
        if hover != self._hover_caption:
            self._hover_caption = hover
            self.setCursor(Qt.CursorShape.SizeAllCursor if hover else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.SizeAllCursor if self._hover_caption else Qt.CursorShape.ArrowCursor)
            self.captionEditFinished.emit()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._dragging and self._hover_caption:
            self._hover_caption = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(300, 520)
