"""Вертикальное превью 9:16 с живым субтитром, который можно перетаскивать."""
from __future__ import annotations

from dataclasses import dataclass
import math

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
VIDEO_HANDLE_HIT = 12.0
VIDEO_HANDLE_INSET = 11.0
MIN_VIDEO_SCALE = 0.1
MAX_VIDEO_SCALE = 2.0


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
    videoSelected = Signal(str)
    videoEditStarted = Signal()
    videoTransformChanged = Signal(str)
    videoEditFinished = Signal()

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
        self.selected_video_id: str = ""
        self._playing_preview = False
        self._video_drag_mode = ""  # "" | "move" | "resize"
        self._video_drag_id = ""
        self._video_drag_start = QPointF()
        self._video_drag_origin = (0.5, 0.5, 1.0)
        self._video_drag_center = QPointF()
        self._video_drag_dist0 = 1.0
        self._hover_video_handle = ""
        self._hover_video_inside = False
        self._live_layers: dict[str, QImage] = {}
        self._live_layer_aspects: dict[str, float] = {}
        self._live_time: float = -1.0
        self.setToolTip("Субтитр можно перетаскивать мышью прямо по превью")

    def set_project(self, project: Project | None) -> None:
        if project is not self.project:
            self._live_layers = {}
            self._live_layer_aspects = {}
            self._live_time = -1.0
        self.project = project

    def set_live_layers(self, layers: dict[str, QImage], aspects: dict[str, float], time: float) -> None:
        """Кадры исходников для мгновенного композита при изменении геометрии."""
        self._live_layers = {k: v for k, v in (layers or {}).items() if v is not None and not v.isNull()}
        self._live_layer_aspects = dict(aspects or {})
        self._live_time = float(time)
        self.update()

    def clear_live_layers(self) -> None:
        if self._live_layers or self._live_layer_aspects:
            self._live_layers = {}
            self._live_layer_aspects = {}
            self._live_time = -1.0
            self.update()

    def _has_live_layers(self) -> bool:
        return bool(self._live_layers) and abs(self._live_time - self._time) < 0.06

    def set_selected_clip(self, clip_id: str) -> None:
        """Какой клип выделен на таймлайне; если это видео — показываем рамку и ручки."""
        self.selected_video_id = clip_id or ""
        self.update()

    def set_playing(self, playing: bool) -> None:
        """Во время воспроизведения ручки скрыты, чтобы не мешать просмотру."""
        self._playing_preview = bool(playing)
        if playing:
            self._video_drag_mode = ""
            self._hover_video_handle = ""
            self._hover_video_inside = False
        self.update()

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

    # ---------------- геометрия видео-слоя и ручек ----------------
    def _active_video_clips(self):
        project = self.project
        if project is None:
            return []
        t = self._time
        layers = []
        for index, clip in enumerate(project.video_clips):
            if clip.start - 1e-6 <= t < clip.start + clip.duration:
                layers.append((int(clip.track), float(clip.start), index, clip))
        # Верхний слой — с большим номером дорожки; внутри дорожки — более поздний клип.
        layers.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in layers]

    def _video_box(self, clip, frame: QRectF | None = None) -> QRectF:
        """Прямоугольник видео в координатах виджета по его scale/x/y."""
        project = self.project
        if project is None or clip is None:
            return QRectF()
        frame = frame if frame is not None else self._calc_video_rect()
        if frame.isEmpty():
            return QRectF()
        scale = max(MIN_VIDEO_SCALE, min(MAX_VIDEO_SCALE, float(clip.scale)))
        width = frame.width() * scale
        if int(getattr(clip, "track", 0)) == 0:
            aspect = float(project.width) / max(1.0, float(project.height))
        else:
            aspect = float(getattr(clip, "aspect", 0.0) or 0.0)
            if aspect <= 0:
                aspect = float(self._live_layer_aspects.get(clip.id, 0.0) or 0.0)
            if aspect <= 0:
                aspect = float(project.width) / max(1.0, float(project.height))
        height = width / max(0.05, aspect)
        cx = frame.left() + float(clip.x) * frame.width()
        cy = frame.top() + float(clip.y) * frame.height()
        return QRectF(cx - width / 2.0, cy - height / 2.0, width, height)

    def _video_handle_points(self, box: QRectF, frame: QRectF) -> dict[str, QPointF]:
        inset = min(VIDEO_HANDLE_INSET, max(1.0, min(frame.width(), frame.height()) * 0.05))
        left, right = frame.left() + inset, frame.right() - inset
        top, bottom = frame.top() + inset, frame.bottom() - inset

        def clamp_x(value: float) -> float:
            return min(max(value, left), right)

        def clamp_y(value: float) -> float:
            return min(max(value, top), bottom)

        return {
            "tl": QPointF(clamp_x(box.left()), clamp_y(box.top())),
            "tr": QPointF(clamp_x(box.right()), clamp_y(box.top())),
            "bl": QPointF(clamp_x(box.left()), clamp_y(box.bottom())),
            "br": QPointF(clamp_x(box.right()), clamp_y(box.bottom())),
        }

    def _selected_active_video(self):
        project = self.project
        if project is None or self._playing_preview or not self.selected_video_id:
            return None
        found = project.find(self.selected_video_id)
        if not found or found[0] != "video":
            return None
        clip = found[2]
        if clip.start - 1e-6 <= self._time < clip.start + clip.duration:
            return clip
        return None

    def _selected_video_handle_at(self, pos: QPointF, frame: QRectF) -> str:
        clip = self._selected_active_video()
        if clip is None:
            return ""
        box = self._video_box(clip, frame)
        for name, point in self._video_handle_points(box, frame).items():
            if abs(pos.x() - point.x()) <= VIDEO_HANDLE_HIT and abs(pos.y() - point.y()) <= VIDEO_HANDLE_HIT:
                return name
        return ""

    def _video_at(self, pos: QPointF, frame: QRectF):
        if self._playing_preview or not frame.contains(pos):
            return None
        for clip in self._active_video_clips():
            if self._video_box(clip, frame).contains(pos):
                return clip
        return None

    def video_geometry(self, clip_id: str | None = None):
        """Публичная геометрия для тестов/отладки: (clip, box, handles) или None."""
        project = self.project
        if project is None:
            return None
        clip_id = clip_id or self.selected_video_id
        found = project.find(clip_id) if clip_id else None
        if not found or found[0] != "video":
            return None
        frame = self._calc_video_rect()
        clip = found[2]
        box = self._video_box(clip, frame)
        return clip, box, self._video_handle_points(box, frame)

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
        use_live = self._has_live_layers()
        if use_live or (self._frame is not None and not self._frame.isNull()):
            if use_live:
                painter.fillRect(rect, QColor("#05070B"))
                self._paint_live_video(painter, rect)
            else:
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

        if self._selected_active_video() is not None:
            # Рамка и ручки выбранного видео; бейдж формата на время редактирования скрыт,
            # чтобы не перекрывать верхнюю левую ручку.
            self._paint_video_controls(painter, rect)
        else:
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

    def _paint_live_video(self, painter: QPainter, frame: QRectF) -> None:
        """Собрать кадр из исходных кадров слоёв с текущими размерами/позициями.

        Используется, пока полный прокси пересобирается: изменение геометрии
        видно сразу, без ожидания ffmpeg.
        """
        project = self.project
        if project is None:
            return
        at = self._live_time
        layers = []
        for index, clip in enumerate(project.video_clips):
            if clip.id not in self._live_layers:
                continue
            if clip.start - 1e-6 <= at < clip.start + clip.duration:
                layers.append((int(clip.track), float(clip.start), index, clip))
        layers.sort(key=lambda item: (item[0], item[1], item[2]))
        for _track, _start, _index, clip in layers:
            image = self._live_layers.get(clip.id)
            if image is None or image.isNull():
                continue
            dest = self._video_box(clip, frame)
            if dest.width() <= 0.5 or dest.height() <= 0.5:
                continue
            sw, sh = float(image.width()), float(image.height())
            source = QRectF(0.0, 0.0, sw, sh)
            if int(clip.track) == 0:
                # V1 повторяет экспорт: центральное кадрирование в пропорции проекта.
                target_aspect = float(project.width) / max(1.0, float(project.height))
                source_aspect = sw / max(1.0, sh)
                if source_aspect > target_aspect:
                    crop_w = sh * target_aspect
                    source = QRectF((sw - crop_w) / 2.0, 0.0, crop_w, sh)
                elif source_aspect < target_aspect:
                    crop_h = sw / target_aspect
                    source = QRectF(0.0, (sh - crop_h) / 2.0, sw, crop_h)
            painter.drawImage(dest, image, source)

    def _paint_video_controls(self, painter: QPainter, frame: QRectF) -> None:
        clip = self._selected_active_video()
        if clip is None:
            return
        box = self._video_box(clip, frame)
        # Пунктирная рамка клипа рисуется только внутри кадра превью.
        painter.save()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(frame, 18, 18)
        painter.setClipPath(clip_path)
        pen = QPen(QColor(ACCENT), 2.4, Qt.PenStyle.DashLine)
        pen.setDashPattern([5.0, 3.0])
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(box.adjusted(1.0, 1.0, -1.0, -1.0), 6.0, 6.0)
        painter.restore()
        # Угловые ручки всегда остаются внутри кадра и доступны, даже если видео
        # больше кадра или сдвинуто за его край.
        handles = self._video_handle_points(box, frame)
        for name, point in handles.items():
            active = self._hover_video_handle == name or (
                self._video_drag_mode == "resize" and self._video_drag_id == clip.id
            )
            radius = 6.6 if active else 5.4
            painter.setPen(QPen(QColor("#101724"), 2.0))
            painter.setBrush(QColor(ACCENT))
            painter.drawEllipse(point, radius, radius)
        # Небольшая подпись текущего размера рядом с рамкой.
        label_font = QFont("Segoe UI", 8)
        label_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(label_font)
        fm = QFontMetricsF(label_font)
        label = f"V{int(clip.track) + 1} · {float(clip.scale) * 100:.0f} %"
        tw = fm.horizontalAdvance(label) + 14
        lx = min(max(box.left(), frame.left() + 8), frame.right() - tw - 8)
        ly = min(max(box.top() - 26, frame.top() + 8), frame.bottom() - 28)
        label_rect = QRectF(lx, ly, tw, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(6, 8, 13, 205))
        painter.drawRoundedRect(label_rect, 6, 6)
        painter.setPen(QColor(ACCENT))
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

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
    @staticmethod
    def _resize_cursor(handle: str) -> Qt.CursorShape:
        if handle in ("tl", "br"):
            return Qt.CursorShape.SizeFDiagCursor
        return Qt.CursorShape.SizeBDiagCursor

    def _begin_video_drag(self, clip, pos: QPointF, mode: str, handle: str, frame: QRectF) -> None:
        self._video_drag_mode = mode
        self._video_drag_id = clip.id
        self._video_drag_start = QPointF(pos)
        self._video_drag_origin = (float(clip.x), float(clip.y), float(clip.scale))
        box = self._video_box(clip, frame)
        self._video_drag_center = box.center()
        self._video_drag_dist0 = max(8.0, math.hypot(pos.x() - box.center().x(), pos.y() - box.center().y()))
        self._hover_caption = False
        self._hover_video_inside = True
        self._hover_video_handle = ""
        self.videoEditStarted.emit()
        if mode == "resize":
            self.setCursor(self._resize_cursor(handle))
        else:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mousePressEvent(self, event) -> None:
        project = self.project
        if event.button() != Qt.MouseButton.LeftButton or project is None or self._playing_preview:
            super().mousePressEvent(event)
            return
        pos = event.position()
        frame = self._calc_video_rect()
        if frame.isEmpty():
            super().mousePressEvent(event)
            return
        # 1. Ручки выбранного видео — изменение размера (приоритет выше субтитра).
        handle = self._selected_video_handle_at(pos, frame)
        if handle:
            clip = self._selected_active_video()
            if clip is not None:
                self._begin_video_drag(clip, pos, "resize", handle, frame)
                event.accept()
                return
        # 2. Субтитр под курсором — перетаскивание субтитра (как раньше).
        geo = self.caption_geometry()
        if geo is not None and geo.hit_rect.contains(pos):
            self._dragging = True
            self._drag_offset = QPointF(
                geo.center_x - pos.x(),
                (geo.top + geo.block_rect.height() / 2.0) - pos.y(),
            )
            self._hover_caption = True
            self._hover_video_inside = False
            self._hover_video_handle = ""
            self.captionEditStarted.emit()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
            return
        # 3. Любое видимое видео под курсором (сверху вниз): выбрать и сразу перемещать.
        clip = self._video_at(pos, frame)
        if clip is not None:
            if clip.id != self.selected_video_id:
                self.selected_video_id = clip.id
                self.videoSelected.emit(clip.id)
            self._begin_video_drag(clip, pos, "move", "", frame)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        project = self.project
        if project is None:
            super().mouseMoveEvent(event)
            return
        pos = event.position()
        # --- Перетаскивание / изменение размера видео ---
        if self._video_drag_mode:
            found = project.find(self._video_drag_id)
            if not found or found[0] != "video":
                self._video_drag_mode = ""
                self._hover_video_inside = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                return
            clip = found[2]
            frame = self._calc_video_rect()
            if frame.width() <= 0 or frame.height() <= 0:
                return
            if self._video_drag_mode == "move":
                dx = (pos.x() - self._video_drag_start.x()) / frame.width()
                dy = (pos.y() - self._video_drag_start.y()) / frame.height()
                nx = min(1.0, max(0.0, self._video_drag_origin[0] + dx))
                ny = min(1.0, max(0.0, self._video_drag_origin[1] + dy))
                ny = min(1.0, max(0.0, ny))
                if abs(nx - clip.x) > 1e-4 or abs(ny - clip.y) > 1e-4:
                    clip.x = nx
                    clip.y = ny
                    self.videoTransformChanged.emit(clip.id)
                    self.update()
            else:
                dist = math.hypot(pos.x() - self._video_drag_center.x(), pos.y() - self._video_drag_center.y())
                new_scale = self._video_drag_origin[2] * dist / max(1.0, self._video_drag_dist0)
                new_scale = min(MAX_VIDEO_SCALE, max(MIN_VIDEO_SCALE, round(new_scale, 3)))
                if abs(new_scale - clip.scale) > 1e-4:
                    clip.scale = new_scale
                    self.videoTransformChanged.emit(clip.id)
                    self.update()
            event.accept()
            return
        # --- Перетаскивание субтитра ---
        if self._dragging:
            rect = self._calc_video_rect()
            if rect.width() > 0 and rect.height() > 0:
                cx = pos.x() + self._drag_offset.x()
                cy = pos.y() + self._drag_offset.y()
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
        # --- Наведение без нажатия: ручки → субтитр → видео → стрелка ---
        frame = self._calc_video_rect()
        if self._playing_preview or frame.isEmpty():
            if self._hover_caption or self._hover_video_handle or self._hover_video_inside:
                self._hover_caption = False
                self._hover_video_handle = ""
                self._hover_video_inside = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                self.update()
            super().mouseMoveEvent(event)
            return
        handle = self._selected_video_handle_at(pos, frame)
        if handle:
            changed = self._hover_video_handle != handle or self._hover_video_inside or self._hover_caption
            self._hover_video_handle = handle
            self._hover_video_inside = False
            self._hover_caption = False
            self.setCursor(self._resize_cursor(handle))
            if changed:
                self.update()
            event.accept()
            return
        geo = self.caption_geometry()
        over_caption = bool(geo is not None and geo.hit_rect.contains(pos))
        if over_caption:
            changed = not self._hover_caption or bool(self._hover_video_handle) or self._hover_video_inside
            self._hover_caption = True
            self._hover_video_handle = ""
            self._hover_video_inside = False
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            if changed:
                self.update()
            event.accept()
            return
        if self._hover_caption:
            self._hover_caption = False
        video = self._video_at(pos, frame)
        inside = video is not None
        if inside != self._hover_video_inside or self._hover_video_handle:
            self._hover_video_inside = inside
            self._hover_video_handle = ""
            self.update()
        self.setCursor(Qt.CursorShape.OpenHandCursor if inside else Qt.CursorShape.ArrowCursor)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        if self._video_drag_mode:
            self._video_drag_mode = ""
            self._hover_video_inside = False
            self._hover_video_handle = ""
            self.videoEditFinished.emit()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            event.accept()
            return
        if self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.SizeAllCursor if self._hover_caption else Qt.CursorShape.ArrowCursor)
            self.captionEditFinished.emit()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._dragging and not self._video_drag_mode:
            if self._hover_caption or self._hover_video_handle or self._hover_video_inside:
                self._hover_caption = False
                self._hover_video_handle = ""
                self._hover_video_inside = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                self.update()
        super().leaveEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(300, 520)
