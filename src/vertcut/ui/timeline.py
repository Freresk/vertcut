"""Многодорожечный таймлайн VertCut: видео V1+ наложения, звуковые A1+, курсор."""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QFrame, QMenu, QScrollArea, QScrollBar, QSizePolicy, QVBoxLayout, QWidget

from ..project import (
    MIN_CLIP_DURATION,
    AudioClip,
    Project,
    VideoClip,
    fmt_time,
)
from ..theme import (
    ACCENT,
    ACCENT_TEXT,
    BG_DEEP,
    BORDER,
    BORDER_SOFT,
    DIM,
    MUTED,
    PANEL,
    PANEL_ALT,
    TEXT,
    VOICE,
    rgba,
)

GUTTER = 86.0
RULER_H = 28.0
LANE_H = 84.0
LANE_GAP = 12.0
TOP_PAD = 10.0
BOTTOM_PAD = 12.0
EDGE_HIT = 7.0
TRACK_LABEL_H = 0.0
MAX_TIMELINE_VIEW_H = 300


def timeline_canvas_height(lane_count: int = 2) -> int:
    lane_count = max(1, int(lane_count))
    return int(TOP_PAD + RULER_H + lane_count * LANE_H + (lane_count - 1) * LANE_GAP + BOTTOM_PAD)


class TimelineCanvas(QWidget):
    seekRequested = Signal(float)
    selectionChanged = Signal(str)
    editStarted = Signal()
    editFinished = Signal()
    modelChanged = Signal()
    zoomRequested = Signal(float, float)  # factor, anchor_x
    scrollRangeChanged = Signal(int, int, int)  # max, page, single
    scrollValueRequested = Signal(int)
    heightChanged = Signal(int)
    message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: Project | None = None
        self.px_per_sec: float = 16.0
        self.offset: float = 0.0
        self.playhead: float = 0.0
        self.selected_id: str = ""
        self._waveforms: dict[str, list[float] | None] = {}
        self._wave_loading: set[str] = set()
        self._mode = ""  # "", "playhead", "trim", "move"
        self._trim_edge = ""
        self._trim_clip_id = ""
        self._trim_start_x = 0.0
        self._trim_orig_in = 0.0
        self._trim_orig_out = 0.0
        self._trim_changed = False
        self._move_clip_id = ""
        self._move_start_x = 0.0
        self._move_start_y = 0.0
        self._move_grab_offset = 0.0
        self._move_dragging = False
        self._drag_time = 0.0
        self._hover_clip_id = ""
        self._hover_edge = ""
        self._hover_rect: QRectF | None = None
        self.setMouseTracking(True)
        self.setFixedHeight(timeline_canvas_height())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("Тяните клип, чтобы переместить его по времени или на другую дорожку • края — обрезка • Ctrl+колесо — масштаб")
        self._last_trim_tip = ""

    # ------------------ настройка ------------------
    def set_project(self, project: Project | None) -> None:
        self.project = project
        self.selected_id = ""
        self._mode = ""
        self._move_dragging = False
        self._move_clip_id = ""
        self._last_trim_tip = ""
        self.offset = 0.0
        self.playhead = 0.0
        self._update_canvas_height()
        self._notify_scroll_range()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._notify_scroll_range()

    def set_selection(self, clip_id: str) -> None:
        if clip_id != self.selected_id:
            self.selected_id = clip_id or ""
            self.update()

    def refresh(self) -> None:
        self._update_canvas_height()
        self._notify_scroll_range()
        self.update()

    def set_playhead(self, t: float, ensure_visible: bool = False) -> None:
        project = self.project
        t = max(0.0, float(t))
        if project:
            t = min(t, max(project.duration, 0.0) + 0.001)
        self.playhead = t
        if ensure_visible:
            x = self.time_to_x(t)
            width = self.width()
            if x < GUTTER + 22 and self.offset > 0:
                self.offset = max(0.0, t * self.px_per_sec - 24)
                self._emit_offset()
            elif x > width - 30:
                self.offset = max(0.0, t * self.px_per_sec - (width - GUTTER) * 0.72)
                self._emit_offset()
        self.update()

    def set_zoom(self, px_per_sec: float, anchor_x: float | None = None) -> None:
        new_pps = max(3.0, min(140.0, float(px_per_sec)))
        if anchor_x is None:
            anchor_x = GUTTER + 20
        anchor_time = self.x_to_time(anchor_x)
        self.px_per_sec = new_pps
        self.offset = max(0.0, anchor_time * new_pps - (anchor_x - GUTTER))
        self._notify_scroll_range()
        self._emit_offset()
        self.update()

    def fit_to_width(self) -> None:
        if not self.project:
            return
        duration = max(self.project.duration, 1.0)
        viewport = max(120.0, self.width() - GUTTER - 26)
        self.px_per_sec = max(4.0, min(64.0, viewport / duration))
        self.offset = 0.0
        self._notify_scroll_range()
        self._emit_offset()
        self.update()

    def visible_width(self) -> float:
        return max(80.0, self.width() - GUTTER)

    def total_content_width(self) -> int:
        duration = self.project.duration if self.project else 0.0
        return int(GUTTER + duration * self.px_per_sec + 44)

    def _notify_scroll_range(self) -> None:
        max_offset = max(0, self.total_content_width() - self.width())
        page = max(1, int(self.width()))
        self.scrollRangeChanged.emit(int(max_offset), page, 20)

    def _emit_offset(self) -> None:
        self.scrollValueRequested.emit(int(round(self.offset)))

    def apply_scroll(self, value: int) -> None:
        new_offset = float(max(0, value))
        if abs(new_offset - self.offset) > 0.01:
            self.offset = new_offset
            self.update()

    # ------------------ координаты ------------------
    def time_to_x(self, t: float) -> float:
        return GUTTER + t * self.px_per_sec - self.offset

    def x_to_time(self, x: float) -> float:
        return max(0.0, (x - GUTTER + self.offset) / self.px_per_sec)

    def _lanes(self) -> list[dict[str, Any]]:
        """Видимые дорожки сверху вниз: V1, наложения V2+, затем A1, A2…"""
        if not self.project:
            return [
                {"kind": "video", "track_index": 0, "clips": [], "title": "ВИДЕО", "sub": "V1", "color": "#7B97FF"},
                {"kind": "audio", "track_index": 0, "clips": [], "title": "АУДИО", "sub": "A1", "color": "#FF8DB7"},
            ]
        lanes: list[dict[str, Any]] = []
        for index, clips in self.project.video_lanes():
            base = index == 0
            lanes.append({
                "kind": "video", "track_index": index, "clips": clips,
                "title": "ВИДЕО" if base else "ПОВЕРХ",
                "sub": f"V{index + 1}",
                "color": "#7B97FF" if base else "#9D8CFF",
            })
        for index, clips in self.project.audio_lanes():
            lanes.append({
                "kind": "audio", "track_index": index, "clips": clips,
                "title": "АУДИО", "sub": f"A{index + 1}", "color": "#FF8DB7",
            })
        return lanes

    def _update_canvas_height(self) -> None:
        height = timeline_canvas_height(len(self._lanes()))
        if self.minimumHeight() != height or self.maximumHeight() != height:
            self.setFixedHeight(height)
            self.heightChanged.emit(height)

    def lane_y(self, track: str, track_index: int = 0) -> float:
        y = TOP_PAD + RULER_H
        for lane in self._lanes():
            if lane["kind"] == track and lane["track_index"] == track_index:
                return y
            y += LANE_H + LANE_GAP
        return TOP_PAD + RULER_H

    def _lane_track_at(self, kind: str, y: float, fallback: int) -> int:
        """Номер дорожки того же типа под курсором (для перетаскивания между слоями)."""
        for lane in self._lanes():
            if lane["kind"] != kind:
                continue
            lane_top = self.lane_y(kind, lane["track_index"])
            if lane_top - LANE_GAP * 0.5 <= y <= lane_top + LANE_H + LANE_GAP * 0.5:
                return int(lane["track_index"])
        return int(fallback)

    def _clip_rect(self, track: str, track_index: int, start: float, duration: float) -> QRectF:
        x = self.time_to_x(start)
        w = duration * self.px_per_sec
        return QRectF(x + 1.0, self.lane_y(track, track_index) + 1.0, max(2.0, w - 2.0), LANE_H - 2.0)

    def _clip_layout(self) -> list[dict[str, Any]]:
        if not self.project:
            return []
        result: list[dict[str, Any]] = []
        for lane in self._lanes():
            kind, track_index = lane["kind"], lane["track_index"]
            for clip in lane["clips"]:
                rect = self._clip_rect(kind, track_index, clip.start, clip.duration)
                result.append({
                    "track": kind, "track_index": track_index, "clip": clip,
                    "start": clip.start, "rect": rect,
                })
        return result

    def _find_layout(self, clip_id: str) -> dict[str, Any] | None:
        for item in self._clip_layout():
            if item["clip"].id == clip_id:
                return item
        return None

    def _edge_at(self, item: dict[str, Any], x: float) -> str:
        rect: QRectF = item["rect"]
        if x < max(GUTTER, rect.left()) - 0.5 or x > rect.right() + 0.5:
            return ""
        if rect.width() < 22.0:
            return ""
        left_distance = abs(x - rect.left())
        right_distance = abs(x - rect.right())
        if left_distance <= EDGE_HIT and left_distance <= right_distance:
            return "left"
        if right_distance <= EDGE_HIT:
            return "right"
        return ""

    def _hit_layout(self, x: float, y: float) -> dict[str, Any] | None:
        for item in self._clip_layout():
            rect: QRectF = item["rect"]
            if rect.contains(x, y):
                return item
        return None

    # ------------------ волны ------------------
    def set_waveform(self, path: str, peaks: list[float] | None) -> None:
        self._waveforms[path] = peaks
        self.update()

    def waveform_for(self, path: str) -> list[float] | None:
        return self._waveforms.get(path)

    # ------------------ события мыши ------------------
    def mousePressEvent(self, event) -> None:
        project = self.project
        if project is None:
            return
        if event.button() == Qt.MouseButton.RightButton:
            item = self._hit_layout(event.position().x(), event.position().y())
            if item:
                self._show_context_menu(item, self.x_to_time(event.position().x()))
                event.accept()
                return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = event.position().x(), event.position().y()
        ruler_top = TOP_PAD
        if y <= ruler_top + RULER_H or not self._hit_layout(x, y) and x >= GUTTER:
            self._mode = "playhead"
            self._drag_time = min(self.x_to_time(x), project.duration)
            self.playhead = self._drag_time
            self._set_cursor("playhead")
            self.seekRequested.emit(self.playhead)
            self.update()
            event.accept()
            return
        item = self._hit_layout(x, y)
        if item is not None:
            clip = item["clip"]
            self.selected_id = clip.id
            self.selectionChanged.emit(clip.id)
            # Клик по клипу тоже перемещает курсор в эту точку.
            t = min(self.x_to_time(x), max(0.0, project.duration - 0.0001))
            self.playhead = t
            self.seekRequested.emit(t)
            edge = self._edge_at(item, x)
            if edge:
                self._mode = "trim"
                self._trim_edge = edge
                self._trim_clip_id = clip.id
                self._trim_start_x = x
                self._trim_orig_in = clip.in_point
                self._trim_orig_out = clip.out_point
                self._trim_changed = False
                self._drag_time = t
                self.editStarted.emit()
                self._last_trim_tip = ""
                self._set_cursor("trim")
            else:
                # Тело клипа: подготовка к свободному перетаскиванию по времени
                # и между дорожками. Реальное движение начнётся после порога 4 px,
                # поэтому простой клик по-прежнему только выбирает клип и двигает курсор.
                self._mode = "move"
                self._move_clip_id = clip.id
                self._move_start_x = x
                self._move_start_y = y
                self._move_grab_offset = self.x_to_time(x) - float(clip.start)
                self._move_dragging = False
                self._drag_time = t
                self._last_trim_tip = ""
                self._set_cursor("inside")
            self.update()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        project = self.project
        if project is None:
            return
        x, y = event.position().x(), event.position().y()
        if self._mode == "playhead":
            self.playhead = min(self.x_to_time(x), project.duration)
            self.seekRequested.emit(self.playhead)
            self._drag_time = self.playhead
            self.update()
            return
        if self._mode == "trim":
            item = self._find_layout(self._trim_clip_id)
            if item is None:
                self._mode = ""
                return
            clip = item["clip"]
            dt = (x - self._trim_start_x) / self.px_per_sec
            try:
                if self._trim_edge == "left":
                    new_in = max(0.0, min(self._trim_orig_out - MIN_CLIP_DURATION, self._trim_orig_in + dt))
                    if abs(new_in - clip.in_point) > 1e-5:
                        project.trim_clip(clip.id, in_point=new_in, out_point=self._trim_orig_out)
                        self._trim_changed = True
                else:
                    new_out = min(clip.source_duration, max(self._trim_orig_in + MIN_CLIP_DURATION, self._trim_orig_out + dt))
                    if abs(new_out - clip.out_point) > 1e-5:
                        project.trim_clip(clip.id, in_point=self._trim_orig_in, out_point=new_out)
                        self._trim_changed = True
            except ValueError:
                pass
            self._drag_time = max(0.0, min(project.duration, self.x_to_time(x)))
            self._last_trim_tip = f"{fmt_time(self._drag_time)}   ·   {clip.duration:.1f} с"
            self.modelChanged.emit()
            self.update()
            return
        if self._mode == "move":
            item = self._find_layout(self._move_clip_id)
            if item is None:
                self._mode = ""
                self._move_dragging = False
                self._last_trim_tip = ""
                return
            clip = item["clip"]
            kind = item["track"]
            dx = x - self._move_start_x
            dy = y - self._move_start_y
            if not self._move_dragging:
                if abs(dx) < 4 and abs(dy) < 4:
                    return
                self._move_dragging = True
                self.editStarted.emit()
                self._set_cursor("move")
            new_start = max(0.0, round(self.x_to_time(x) - self._move_grab_offset, 2))
            target_track = self._lane_track_at(kind, y, clip.track)
            if abs(new_start - clip.start) > 1e-6 or target_track != clip.track:
                self.project.move_clip(clip.id, new_start, target_track)
                self.selected_id = clip.id
                self._update_canvas_height()
                self._notify_scroll_range()
                self._drag_time = new_start
                self._last_trim_tip = (
                    f"{fmt_time(new_start)}   ·   {'V' if kind == 'video' else 'A'}{target_track + 1}"
                )
                self.modelChanged.emit()
                self.update()
            return
        # Наведение: меняем курсор над краями/клипами.
        if y <= TOP_PAD + RULER_H and x >= GUTTER:
            self._hover_clip_id, self._hover_edge = "", ""
            self._set_cursor("ruler")
            return
        item = self._hit_layout(x, y)
        if item:
            clip = item["clip"]
            edge = self._edge_at(item, x)
            self._hover_clip_id = clip.id
            self._hover_edge = edge
            self._set_cursor("edge" if edge else "inside")
        else:
            self._hover_clip_id, self._hover_edge = "", ""
            self._set_cursor("default")

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._mode == "trim":
            if self._trim_changed:
                self._trim_changed = False
                self.editFinished.emit()
            else:
                # Снимок уже сделан в editStarted; отменяем пустую запись в истории.
                self.editFinished.emit()
            self._mode = ""
            self._last_trim_tip = ""
            self.update()
        elif self._mode == "move":
            was_dragging = self._move_dragging
            self._move_dragging = False
            self._move_clip_id = ""
            self._mode = ""
            self._last_trim_tip = ""
            self._set_cursor("default")
            self.update()
            if was_dragging:
                self.editFinished.emit()
        elif self._mode == "playhead":
            self._mode = ""
            self._set_cursor("default")
        event.accept()

    def leaveEvent(self, event) -> None:
        if not self._mode:
            self._hover_clip_id, self._hover_edge = "", ""
            self._set_cursor("default")
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        if self.project is None:
            return
        mods = event.modifiers()
        delta = event.angleDelta().y()
        if mods & Qt.KeyboardModifier.ControlModifier:
            factor = 1.15 if delta > 0 else 1 / 1.15
            self.zoomRequested.emit(factor, event.position().x())
            event.accept()
            return
        # При нескольких дорожках обычное колесо прокручивает их по вертикали
        # (через QScrollArea), а Shift+колесо — по горизонтали.
        viewport = self.parentWidget()
        if not (mods & Qt.KeyboardModifier.ShiftModifier) and viewport is not None and self.height() > viewport.height() + 1:
            event.ignore()
            return
        # Горизонтальная прокрутка колесом/Shift+колесом.
        step = int(-delta / 120.0 * 90)
        if step:
            self.scrollValueRequested.emit(int(round(self.offset + step)))
        event.accept()

    def _set_cursor(self, kind: str) -> None:
        shapes = {
            "edge": Qt.CursorShape.SizeHorCursor,
            "trim": Qt.CursorShape.SizeHorCursor,
            "inside": Qt.CursorShape.PointingHandCursor,
            "move": Qt.CursorShape.ClosedHandCursor,
            "ruler": Qt.CursorShape.PointingHandCursor,
            "playhead": Qt.CursorShape.SizeHorCursor,
        }
        self.setCursor(shapes.get(kind, Qt.CursorShape.ArrowCursor))

    def _show_context_menu(self, item: dict[str, Any], click_time: float) -> None:
        project = self.project
        if project is None:
            return
        clip = item["clip"]
        self.selected_id = clip.id
        self.selectionChanged.emit(clip.id)
        self.update()
        menu = QMenu(self)
        split_action = menu.addAction("Разделить здесь")
        delete_action = menu.addAction("Удалить фрагмент")
        dup_action = menu.addAction("Дублировать")
        join_action = menu.addAction("Склеить с предыдущим")
        from ..project import can_join_with_previous

        join_action.setEnabled(can_join_with_previous(project, clip.id))
        chosen = menu.exec(self.mapToGlobal(self.cursor().pos()))
        if chosen is None:
            return
        changed = False
        self.editStarted.emit()
        if chosen == split_action:
            local = click_time - item["start"]
            if 0 < local < clip.duration:
                new_id = project.split_clip(clip.id, click_time)
                changed = new_id is not None
                if new_id:
                    self.selected_id = new_id
                    self.selectionChanged.emit(new_id)
        elif chosen == delete_action:
            changed = project.delete_clip(clip.id)
            self.selected_id = ""
            self.selectionChanged.emit("")
        elif chosen == dup_action:
            new_id = project.duplicate_clip(clip.id)
            changed = new_id is not None
            if new_id:
                self.selected_id = new_id
                self.selectionChanged.emit(new_id)
        elif chosen == join_action:
            # Запоминаем предыдущий клип до склейки: join_with_previous
            # оставляет его и удаляет текущий.
            prev_id = ""
            lanes = project.video_lanes() if item["track"] == "video" else project.audio_lanes()
            for track_index, lane in lanes:
                if track_index != clip.track:
                    continue
                for i, c in enumerate(lane):
                    if c.id == clip.id and i > 0:
                        prev_id = lane[i - 1].id
                        break
                break
            changed = project.join_with_previous(clip.id)
            if changed:
                self.selected_id = prev_id
                self.selectionChanged.emit(prev_id)
        if changed:
            self.modelChanged.emit()
            self.editFinished.emit()
            self.update()
        else:
            self.editFinished.emit()

    # ------------------ отрисовка ------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        painter.fillRect(self.rect(), QColor(PANEL_ALT))
        # тонкая рамка канвы
        painter.setPen(QPen(QColor(BORDER_SOFT), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)

        view_left = GUTTER
        view_right = float(self.width())
        painter.save()
        painter.setClipRect(QRectF(view_left, TOP_PAD, max(0.0, view_right - view_left), self.height() - TOP_PAD))

        self._draw_ruler(painter, view_left, view_right)
        self._draw_lanes(painter, view_left, view_right)
        self._draw_playhead(painter)

        # Подсказка при перетаскивании края.
        if (self._mode == "trim" or (self._mode == "move" and self._move_dragging)) and self._last_trim_tip:
            tip_font = QFont("Segoe UI", 9)
            tip_font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(tip_font)
            fm = QFontMetricsF(tip_font)
            tw = fm.horizontalAdvance(self._last_trim_tip) + 18
            tx = max(view_left + 6, min(view_right - tw - 6, self.time_to_x(self._drag_time) - tw / 2))
            ty = TOP_PAD + 38
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(rgba("#05070B", 0.92))
            painter.drawRoundedRect(QRectF(tx, ty, tw, 24), 7, 7)
            painter.setPen(QColor(ACCENT))
            painter.drawText(QRectF(tx, ty, tw, 24), Qt.AlignmentFlag.AlignCenter, self._last_trim_tip)

        painter.restore()
        # Левая колонка непрозрачно закрывает клипы, уехавшие под неё при прокрутке,
        # и только затем поверх фона рисуются подписи дорожек.
        painter.fillRect(
            QRectF(0, TOP_PAD, GUTTER - 2, self.height() - TOP_PAD),
            QColor(PANEL_ALT),
        )
        self._draw_lane_labels(painter)

    def _draw_ruler(self, painter: QPainter, left: float, right: float) -> None:
        project = self.project
        painter.save()
        ruler_rect = QRectF(left, TOP_PAD, max(0.0, right - left), RULER_H)
        painter.fillRect(QRectF(0, TOP_PAD, self.width(), RULER_H), QColor(PANEL_ALT))
        # Выбор шага сетки под масштаб.
        target_px = 74.0
        candidates = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200]
        step = next((c for c in candidates if c * self.px_per_sec >= target_px), candidates[-1])
        minor = step / 5.0 if step >= 5 else step / 4.0
        view_start = max(0.0, (left - GUTTER + self.offset) / self.px_per_sec)
        view_end = (right - GUTTER + self.offset) / self.px_per_sec
        duration = project.duration if project else 0.0
        # Линейка заканчивается на длительности проекта; пустой проект показывает только 0:00.
        view_end = min(view_end, max(0.0, duration))
        first_minor = math.floor(view_start / minor) * minor
        t = first_minor
        label_font = QFont("Segoe UI", 8)
        label_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(label_font)
        fm = QFontMetricsF(label_font)
        eps = 1e-6
        guard = 0
        while t <= view_end + 1e-6 and guard < 600:
            guard += 1
            x = self.time_to_x(t)
            is_major = abs(round(t / step) - t / step) < 1e-4
            if is_major:
                painter.setPen(QPen(QColor("#303B52"), 1))
                painter.drawLine(QPointF(x, TOP_PAD + RULER_H - 9), QPointF(x, TOP_PAD + RULER_H))
                text = fmt_time(t).split(".")[0] if step >= 1 else f"{t:.1f}"
                if t >= 60:
                    text = f"{int(t // 60)}:{int(round(t % 60)):02d}"
                else:
                    text = f"0:{int(round(t)):02d}" if step >= 1 else f"{t:.1f}"
                tw = fm.horizontalAdvance(text)
                tx = x + 5
                if tx + tw < right - 4 and tx > left + 2:
                    painter.setPen(QColor(MUTED))
                    painter.drawText(QPointF(tx, TOP_PAD + 13), text)
            elif minor > 0:
                painter.setPen(QPen(QColor("#2A3448"), 1))
                painter.drawLine(QPointF(x, TOP_PAD + RULER_H - 5), QPointF(x, TOP_PAD + RULER_H))
            t = round((t + minor) / minor) * minor if minor > 0 else t + 1.0
            if abs(t) < eps:
                t = 0.0
        painter.setPen(QPen(QColor(BORDER_SOFT), 1))
        painter.drawLine(QPointF(0, TOP_PAD + RULER_H), QPointF(self.width(), TOP_PAD + RULER_H))

        # Сетка в зоне дорожек.
        grid_first = math.floor(view_start / step) * step
        t = grid_first
        guard = 0
        while t <= view_end + 1e-6 and guard < 300:
            guard += 1
            x = self.time_to_x(t)
            painter.setPen(QPen(QColor(255, 255, 255, 10), 1))
            painter.drawLine(QPointF(x, TOP_PAD + RULER_H + 1), QPointF(x, self.height() - BOTTOM_PAD))
            t += step
        painter.restore()

    def _draw_lanes(self, painter: QPainter, left: float, right: float) -> None:
        project = self.project
        lane_left = GUTTER
        lane_w = max(1.0, right - lane_left)
        lanes = self._lanes()
        for lane in lanes:
            kind, track_index, clips = lane["kind"], lane["track_index"], lane["clips"]
            y = self.lane_y(kind, track_index)
            lane_rect = QRectF(lane_left, y, lane_w, LANE_H)
            if not project or not clips:
                painter.setPen(QPen(QColor("#2B3650"), 1, Qt.PenStyle.DashLine))
                painter.setBrush(QColor("#121927"))
                painter.drawRoundedRect(lane_rect.adjusted(1, 1, -1, -1), 10, 10)
                hint = ""
                if kind == "video" and track_index == 0:
                    hint = "Перетащите видео сюда или нажмите «+ Видео» — оно появится на отдельной дорожке"
                elif kind == "audio" and track_index == 0:
                    hint = "Добавьте музыку или озвучку — появится отдельная звуковая дорожка"
                if hint:
                    hint_font = QFont("Segoe UI", 10)
                    hint_font.setWeight(QFont.Weight.DemiBold)
                    painter.setFont(hint_font)
                    painter.setPen(QColor(DIM))
                    hint_rect = QRectF(lane_left + 14, y, lane_w - 24, LANE_H)
                    painter.drawText(hint_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, hint)
        # Клипы.
        for item in self._clip_layout():
            rect: QRectF = item["rect"]
            if rect.right() < GUTTER - 2 or rect.left() > right + 2:
                continue
            self._draw_clip(painter, item)
        # Затемняем левую часть под гуттер, чтобы клипы не заезжали на подписи.
        painter.fillRect(QRectF(0, TOP_PAD, GUTTER - 2, self.height() - TOP_PAD), QColor(PANEL_ALT))

    def _draw_lane_labels(self, painter: QPainter) -> None:
        for lane in self._lanes():
            kind, track_index, clips = lane["kind"], lane["track_index"], lane["clips"]
            title, color, sub = lane["title"], lane["color"], lane["sub"]
            y = self.lane_y(kind, track_index)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(13, y + 13, 4, 22), 2, 2)
            title_font = QFont("Segoe UI", 8)
            title_font.setWeight(QFont.Weight.Bold)
            title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
            painter.setFont(title_font)
            painter.setPen(QColor(TEXT))
            painter.drawText(QRectF(24, y + 9, 58, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
            sub_font = QFont("Segoe UI", 8)
            painter.setFont(sub_font)
            painter.setPen(QColor(DIM))
            painter.drawText(QRectF(24, y + 27, 58, 15), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, sub)
            if self.project:
                lane_end = max((c.start + c.duration for c in clips), default=0.0)
                painter.setPen(QColor(MUTED))
                painter.drawText(
                    QRectF(24, y + 44, 58, 15), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    fmt_time(lane_end).split(".")[0],
                )

    def _draw_clip(self, painter: QPainter, item: dict[str, Any]) -> None:
        track = item["track"]
        clip = item["clip"]
        rect: QRectF = item["rect"]
        selected = clip.id == self.selected_id
        hovered = clip.id == self._hover_clip_id
        is_video = isinstance(clip, VideoClip)
        if is_video:
            top_color, bottom_color, border_color = "#4163D8", "#253E93", "#7895FF"
        elif clip.kind == "music":
            top_color, bottom_color, border_color = "#249C86", "#124F52", "#58D8BD"
        else:
            top_color, bottom_color, border_color = "#B44A80", "#5A2449", "#FF92BE"
        if selected:
            top_color, bottom_color = (("#4D70EC", "#2B479F") if is_video else (("#C45690", "#682B55") if clip.kind == "voice" else ("#2AAE96", "#1A605C")))
        rad = min(10.0, max(4.0, rect.width() / 8.0, 4.0))
        path = QPainterPath()
        path.addRoundedRect(rect, rad, rad)

        if selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(rgba(ACCENT, 0.18))
            painter.drawRoundedRect(rect.adjusted(-2.5, -2.5, 2.5, 2.5), rad + 2, rad + 2)

        painter.save()
        painter.setClipPath(path)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        grad.setColorAt(0.0, QColor(top_color))
        grad.setColorAt(1.0, QColor(bottom_color))
        painter.fillRect(rect, grad)
        # Лёгкие диагональные штрихи — плёнка.
        painter.setPen(QPen(QColor(255, 255, 255, 8), 1))
        step = 18.0
        sx = rect.left() - rect.height()
        while sx < rect.right():
            painter.drawLine(QPointF(sx, rect.bottom()), QPointF(sx + rect.height(), rect.top()))
            sx += step
        # Верхняя светлая кромка.
        painter.fillRect(QRectF(rect.left(), rect.top(), rect.width(), 1.4), QColor(255, 255, 255, 28))
        # Контент: заголовок, длительность, волна / бейдж CC.
        # Если клип прокручен влево под колонку дорожек, текст «прилипает» к её
        # правой границе и остаётся читаемым в видимой части клипа.
        content_left = max(rect.left(), GUTTER)
        text_left = content_left + 11
        text_right = rect.right() - 11
        top_pill_h = 19.0
        pad_x = 11.0
        if rect.width() > 50:
            # Номер/иконка.
            badge_text = "ВИДЕО" if is_video else ("МУЗЫКА" if clip.kind == "music" else "ОЗВУЧКА")
            badge_font = QFont("Segoe UI", 7)
            badge_font.setWeight(QFont.Weight.Bold)
            badge_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
            painter.setFont(badge_font)
            fm = QFontMetricsF(badge_font)
            bw = fm.horizontalAdvance(badge_text) + 13
            pill_rect = QRectF(max(rect.left() + 9, GUTTER + 9), rect.top() + 8, bw, 17)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(5, 8, 16, 82))
            painter.drawRoundedRect(pill_rect, 5, 5)
            painter.setPen(QColor(255, 255, 255, 190))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, badge_text)
            top_pill_h = 26.0

            # CC-бейдж для аудио с распознанными субтитрами.
            cc_right = rect.right() - 9
            if isinstance(clip, AudioClip) and clip.captions:
                enabled = clip.captions_enabled and (self.project.subtitles_enabled if self.project else True)
                cc_rect = QRectF(cc_right - 27, rect.top() + 7, 27, 18)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(ACCENT) if enabled else QColor(20, 26, 38, 190))
                painter.drawRoundedRect(cc_rect, 5, 5)
                cc_font = QFont("Segoe UI", 7)
                cc_font.setWeight(QFont.Weight.Black)
                painter.setFont(cc_font)
                painter.setPen(QColor(ACCENT_TEXT) if enabled else QColor("#98A3B8"))
                painter.drawText(cc_rect, Qt.AlignmentFlag.AlignCenter, "CC")
                cc_right -= 33
            title_font = QFont("Segoe UI", 10)
            title_font.setWeight(QFont.Weight.Bold)
            painter.setFont(title_font)
            tfm = QFontMetricsF(title_font)
            title = clip.title or "Без названия"
            avail_w = max(10.0, rect.right() - 9.0 - (content_left + 9.0))
            if not is_video:
                avail_w = max(10.0, cc_right - (content_left + 9.0) - 4)
            elided = tfm.elidedText(title, Qt.TextElideMode.ElideRight, avail_w)
            painter.setPen(QColor(255, 255, 255, 245))
            painter.drawText(QRectF(content_left + 9, rect.top() + top_pill_h + 1, max(10.0, avail_w + 2), 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)

            # Длительность.
            if rect.width() > 110:
                dur_text = fmt_time(clip.duration)
                dur_font = QFont("Segoe UI", 8)
                dur_font.setWeight(QFont.Weight.DemiBold)
                painter.setFont(dur_font)
                painter.setPen(QColor(255, 255, 255, 170))
                painter.drawText(QRectF(content_left + 9, rect.bottom() - 21, max(10.0, rect.right() - 9.0 - (content_left + 9.0)), 15), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, dur_text)
                if isinstance(clip, AudioClip) and clip.captions:
                    count = sum(1 for c in clip.captions if c.end > clip.in_point and c.start < clip.out_point)
                    sub = f"{count} фраз"
                    painter.drawText(QRectF(content_left + 9, rect.bottom() - 21, max(10.0, rect.right() - 9.0 - (content_left + 9.0)), 15), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, sub)
                elif isinstance(clip, VideoClip) and rect.width() > 170:
                    src = f"исходник {fmt_time(clip.source_duration)}"
                    painter.setPen(QColor(255, 255, 255, 105))
                    painter.drawText(QRectF(content_left + 9, rect.bottom() - 21, max(10.0, rect.right() - 9.0 - (content_left + 9.0)), 15), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, src)

        # Волна для аудио.
        if isinstance(clip, AudioClip) and rect.width() > 24:
            self._draw_waveform(painter, clip, rect, selected)

        # Затемнение невыбранных для контраста.
        if not selected and hovered:
            painter.fillRect(rect, QColor(255, 255, 255, 12))
        painter.restore()

        # Рамка и «ручки» обрезки.
        if selected:
            pen = QPen(QColor(ACCENT), 2.0)
        elif hovered:
            pen = QPen(QColor(border_color), 1.5)
        else:
            pen = QPen(QColor(255, 255, 255, 20), 1)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), rad, rad)

        if selected and rect.width() >= 22:
            handle_color = QColor(ACCENT)
            for side in ("left", "right"):
                if side == "left":
                    hx = rect.left() + 3.0
                else:
                    hx = rect.right() - 5.0
                active = self._mode == "trim" and self._trim_clip_id == clip.id and self._trim_edge == side
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(handle_color if (active or self._hover_clip_id == clip.id and self._hover_edge == side) else rgba(ACCENT, 0.82))
                painter.drawRoundedRect(QRectF(hx, rect.center().y() - 13, 3.0, 26), 1.5, 1.5)

    def _draw_waveform(self, painter: QPainter, clip: AudioClip, rect: QRectF, selected: bool) -> None:
        peaks = self._waveforms.get(clip.path)
        if not peaks:
            # Заглушка-линия, пока волна не загружена.
            painter.setPen(QPen(QColor(255, 255, 255, 34), 1))
            cy = rect.center().y() + 7
            x = rect.left() + 12
            while x < rect.right() - 4:
                h = 3 + 4 * abs(math.sin(x * 0.3))
                painter.drawLine(QPointF(x, cy - h), QPointF(x, cy + h))
                x += 5
            return
        n = len(peaks)
        if n < 2 or clip.source_duration <= 0:
            return
        top = rect.top() + 42.0
        bottom = rect.bottom() - 25.0
        if bottom - top < 10:
            return
        center = (top + bottom) / 2.0
        amp = (bottom - top) / 2.0
        clip_width = rect.width()
        start_x = max(rect.left() + 4, rect.left())
        end_x = rect.right() - 4
        if end_x <= start_x:
            return
        painter.save()
        clip_path = QPainterPath()
        rad = min(10.0, max(4.0, rect.width() / 8.0, 4.0))
        clip_path.addRoundedRect(rect, rad, rad)
        painter.setClipPath(clip_path)
        wave_color = QColor(255, 255, 255, 150 if selected else 112)
        # Заливка-зеркало по пикселям.
        step = 1.0 if clip_width < 500 else 2.0
        x = start_x
        bars: list[tuple[float, float, float]] = []
        while x <= end_x:
            pos_frac = (x - rect.left()) / max(1.0, clip_width)
            src_time = clip.in_point + pos_frac * clip.duration
            frac = src_time / clip.source_duration
            i0 = int(max(0.0, min(0.999, frac)) * n)
            i1 = int(max(0.0, min(0.999, frac + (step / max(1.0, clip_width)) * (clip.duration / clip.source_duration) * 2.0)) * n)
            if i1 < i0:
                i1 = i0
            peak = max(peaks[i0:i1 + 2]) if i1 + 2 <= n else max(peaks[i0:])
            peak = max(0.04, min(1.0, peak))
            h = peak * amp
            bars.append((x, center - h, center + h))
            x += step
        if bars:
            # Полупрозрачная заливка: протягиваем контур по верхним и нижним точкам.
            fill = QPainterPath()
            fill.moveTo(bars[0][0], center)
            for bx, top_y, _ in bars:
                fill.lineTo(bx, top_y)
            for bx, _, bot_y in reversed(bars):
                fill.lineTo(bx, bot_y)
            fill.closeSubpath()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 28))
            painter.drawPath(fill)
            painter.setPen(QPen(wave_color, 1.15))
            for bx, top_y, bot_y in bars:
                painter.drawLine(QPointF(bx, top_y), QPointF(bx, bot_y))
        painter.restore()

    def _draw_playhead(self, painter: QPainter) -> None:
        x = self.time_to_x(self.playhead)
        if x < GUTTER - 1 or x > self.width() + 1:
            return
        top = TOP_PAD + 2
        bottom = self.height() - BOTTOM_PAD - 2
        painter.save()
        painter.setClipRect(QRectF(GUTTER, 0, max(0.0, self.width() - GUTTER), self.height()))
        # Свечение.
        painter.setPen(QPen(rgba(ACCENT, 0.16), 7))
        painter.drawLine(QPointF(x, top + 8), QPointF(x, bottom))
        painter.setPen(QPen(QColor(ACCENT), 1.7))
        painter.drawLine(QPointF(x, top + 8), QPointF(x, bottom))
        # Треугольный маркер на линейке.
        tri = QPainterPath()
        tri.moveTo(x - 6.5, top)
        tri.lineTo(x + 6.5, top)
        tri.lineTo(x + 6.5, top + 7)
        tri.lineTo(x, top + 13)
        tri.lineTo(x - 6.5, top + 7)
        tri.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT))
        painter.drawPath(tri)
        painter.restore()


class TimelinePanel(QWidget):
    """Канва таймлайна + горизонтальная прокрутка. Делегирует основные методы канве."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.canvas = TimelineCanvas(self)
        self.vscroll = QScrollArea(self)
        self.vscroll.setWidgetResizable(True)
        self.vscroll.setFrameShape(QFrame.Shape.NoFrame)
        self.vscroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.vscroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.vscroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.vscroll.setWidget(self.canvas)
        self.scrollbar = QScrollBar(Qt.Orientation.Horizontal, self)
        self.scrollbar.setFixedHeight(10)
        layout.addWidget(self.vscroll)
        layout.addWidget(self.scrollbar)
        self._on_canvas_height_changed(self.canvas.height())
        self.canvas.heightChanged.connect(self._on_canvas_height_changed)
        self.scrollbar.valueChanged.connect(self.canvas.apply_scroll)
        self.canvas.scrollValueRequested.connect(self._set_scroll_value)
        self.canvas.scrollRangeChanged.connect(self._on_scroll_range)
        self.canvas.zoomRequested.connect(self._on_zoom_requested)

    def _on_canvas_height_changed(self, height: int) -> None:
        view_height = min(int(height), MAX_TIMELINE_VIEW_H)
        self.vscroll.setFixedHeight(view_height)
        self.setFixedHeight(view_height + 12)

    def _set_scroll_value(self, value: int) -> None:
        self.scrollbar.setValue(max(self.scrollbar.minimum(), min(self.scrollbar.maximum(), value)))

    def _on_scroll_range(self, maximum: int, page: int, single: int) -> None:
        self.scrollbar.blockSignals(True)
        self.scrollbar.setRange(0, max(0, maximum))
        self.scrollbar.setPageStep(max(1, page))
        self.scrollbar.setSingleStep(max(1, single))
        self.scrollbar.setValue(int(round(self.canvas.offset)))
        self.scrollbar.blockSignals(False)

    def _on_zoom_requested(self, factor: float, anchor_x: float) -> None:
        self.canvas.set_zoom(self.canvas.px_per_sec * factor, anchor_x)

    def set_project(self, project: Project | None) -> None:
        self.canvas.set_project(project)
        self.scrollbar.setValue(0)

    def refresh(self) -> None:
        self.canvas.refresh()

    def fit_to_width(self) -> None:
        self.canvas.fit_to_width()

    def zoom_in(self) -> None:
        anchor = self.canvas.time_to_x(self.canvas.playhead)
        anchor = max(GUTTER + 10, min(self.canvas.width() - 20, anchor))
        self.canvas.set_zoom(self.canvas.px_per_sec * 1.25, anchor)

    def zoom_out(self) -> None:
        anchor = self.canvas.time_to_x(self.canvas.playhead)
        anchor = max(GUTTER + 10, min(self.canvas.width() - 20, anchor))
        self.canvas.set_zoom(self.canvas.px_per_sec / 1.25, anchor)
