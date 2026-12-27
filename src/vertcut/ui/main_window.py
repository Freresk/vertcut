"""Главное окно VertCut: медиатека, превью, свойства, таймлайн и все сценарии монтажа."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

from PySide6.QtCore import QEvent, QStandardPaths, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import load_config, remember_recent, save_config, update_config
from ..filetypes import AUDIO_FILTER, EXPORT_FILTER, PROJECT_FILTER, VIDEO_FILTER, is_audio_path, is_video_path
from ..paths import asset_path, cache_dir
from ..project import (
    MIN_CLIP_DURATION,
    AudioClip,
    Caption,
    Project,
    SubtitleStyle,
    VideoClip,
    add_audio,
    add_video,
    apply_ai_cuts,
    can_join_with_previous,
    delete_clip,
    duplicate_clip,
    fmt_clock,
    fmt_time,
    join_with_previous,
    load_project,
    reorder_clip,
    save_project,
    set_captions,
    split_at,
    split_clip,
    trim_clip,
)
from ..theme import ACCENT, BG, BORDER, DANGER, MUTED, OK, PANEL, PANEL_ALT, PINK, TEXT, VIDEO, VOICE
from ..version import APP_NAME, APP_VERSION, RELEASES_PAGE
from .controls import PlayButton
from .dialogs import (
    AIConfirmDialog,
    AICutDialog,
    ExtractAudioDialog,
    RecordDialog,
    SettingsDialog,
    SubtitleStyleDialog,
    TaskDialog,
    UpdateDialog,
)
from .preview import PreviewWidget
from .timeline import TimelinePanel
from .workers import FrameLoader, TaskThread

_MEDIA_IMPORT_ERROR = ""


def _section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setObjectName("sectionTitle")
    return label


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


def _button(text: str, object_name: str = "tool", tooltip: str = "") -> QPushButton:
    btn = QPushButton(text)
    if object_name:
        btn.setObjectName(object_name)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", (name or "").strip())
    cleaned = cleaned.strip(" .")
    return cleaned or "vertcut"


def _plural_tracks(count: int) -> str:
    n = abs(int(count)) % 100
    if 11 <= n <= 14:
        return "дорожек"
    n %= 10
    if n == 1:
        return "дорожка"
    if 2 <= n <= 4:
        return "дорожки"
    return "дорожек"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = load_config()
        self.project = Project()
        self.current_time = 0.0
        self.selected_id = ""
        self.dirty = False
        self.undo_stack: list[str] = []
        self.redo_stack: list[str] = []
        self._pending_snapshot: str | None = None
        self._syncing_inspector = False
        self._playing = False
        self._latest_frame_gen = -1
        self._latest_proxy_frame_gen = -1
        self._still_source = ""
        self._video_transcripts: dict[tuple, list[Caption]] = {}
        self._waveform_workers: list[TaskThread] = []
        self._waveforms_requested: set[str] = set()
        self._allow_close = False
        self._auto_update_running = False
        self._auto_update_worker: TaskThread | None = None
        self._preview_player = None
        self._preview_audio_output = None
        self._proxy_video_sink = None
        self._proxy_ready_fp = ""
        self._proxy_ready_path = ""
        self._proxy_loaded_fp = ""
        self._proxy_loading_fp = ""
        self._proxy_failed_fp = ""
        self._proxy_building_fp = ""
        self._proxy_pending: tuple[str, Project] | None = None
        self._proxy_worker: TaskThread | None = None
        self._proxy_cancel_event = None
        self._proxy_generation = 0
        self._proxy_stale_paths: list[str] = []
        self._player_seek_skip_until = 0.0
        self._live_worker: TaskThread | None = None
        self._live_pending: tuple[int, float] | None = None
        self._live_generation = 0
        self._background_threads: set[TaskThread] = set()
        self._last_export_path = ""
        self._shortcuts: list[QShortcut] = []

        self.setWindowTitle(f"{APP_NAME} — монтаж вертикальных видео")
        icon_file = asset_path("vertcut.ico")
        if icon_file.exists():
            self.setWindowIcon(QIcon(str(icon_file)))
        self.resize(1500, 960)
        self.setMinimumSize(1200, 840)
        self.setAcceptDrops(True)

        self._build_ui()
        self._bind_signals()
        self._bind_shortcuts()

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(30)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._frame_loader = FrameLoader(self)
        self._frame_loader.loaded.connect(self._on_frame_loaded)
        self._proxy_frame_loader = FrameLoader(self)
        self._proxy_frame_loader.loaded.connect(self._on_proxy_frame_loaded)
        self._proxy_timer = QTimer(self)
        self._proxy_timer.setSingleShot(True)
        self._proxy_timer.setInterval(220)
        self._proxy_timer.timeout.connect(self._start_proxy_build)

        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setStyleSheet(
            f"QStatusBar {{ background:{BG}; color:{MUTED}; border:none; font-size:11px; padding:0 6px; }}"
            f"QStatusBar::item {{ border:none; }}"
        )
        self.statusBar().showMessage("Готово. Добавьте видео, чтобы начать монтаж.", 5000)
        self._refresh_all()
        QTimer.singleShot(0, self._initial_layout)
        if not os.environ.get("VERTCUT_NO_AUTO_UPDATE"):
            QTimer.singleShot(3200, self._auto_check_updates)

    # ================================================================
    # Построение интерфейса
    # ================================================================
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("centralRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 6)
        outer.setSpacing(10)

        self._build_topbar(outer)

        body = QHBoxLayout()
        body.setSpacing(12)
        outer.addLayout(body, 1)

        left_frame = self._build_left_panel()
        body.addWidget(self._scroll_wrap(left_frame, 270))
        body.addWidget(self._build_preview_panel(), 1)
        body.addWidget(self._build_inspector_panel())

        outer.addLayout(self._build_timeline_section())

    def _scroll_wrap(self, inner: QWidget, width: int) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFixedWidth(width)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } QScrollArea > QWidget > QWidget { background: transparent; }")
        inner.setMinimumWidth(0)
        inner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(inner)
        return scroll

    def _build_topbar(self, outer: QVBoxLayout) -> None:
        bar = QHBoxLayout()
        bar.setSpacing(9)
        bar.setContentsMargins(2, 0, 2, 2)

        logo = QLabel("V")
        logo.setFixedSize(40, 40)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setStyleSheet(
            f"background:{ACCENT}; color:#141821; border-radius:11px; font-size:24px; font-weight:900;"
        )
        bar.addWidget(logo)

        brand = QVBoxLayout()
        brand.setSpacing(0)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(8)
        title = QLabel("VertoCut")
        title.setObjectName("brandTitle")
        brand_row.addWidget(title)
        badge = QLabel("SHORTS 9:16")
        badge.setObjectName("brandBadge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_row.addWidget(badge)
        brand_row.addStretch(1)
        brand.addLayout(brand_row)
        caption = QLabel("монтаж вертикальных видео")
        caption.setStyleSheet("color:#7C8AA4; font-size:10px; font-weight:600;")
        brand.addWidget(caption)
        bar.addLayout(brand)

        bar.addSpacing(6)
        vline = QFrame()
        vline.setObjectName("vline")
        vline.setFixedHeight(28)
        bar.addWidget(vline)
        bar.addSpacing(2)

        self.project_name_edit = QLineEdit(self.project.name)
        self.project_name_edit.setFixedWidth(260)
        self.project_name_edit.setMaxLength(80)
        self.project_name_edit.setPlaceholderText("Название проекта")
        self.project_name_edit.setToolTip("Название проекта — используется в имени файла экспорта")
        self.project_name_edit.setStyleSheet(
            "QLineEdit { background: transparent; border: 1px solid transparent; border-radius: 8px; "
            "font-size: 13px; font-weight: 700; color: #DCE5F5; padding: 6px 8px; }"
            "QLineEdit:hover { background: #111622; border-color: #202A3D; }"
            "QLineEdit:focus { background: #0B0F17; border-color: #FFE04A; }"
        )
        bar.addWidget(self.project_name_edit)
        bar.addStretch(1)

        self.settings_btn = _button("Настройки", "ghost", "API-ключ DeepSeek, язык распознавания, автообновления")
        self.updates_btn = _button("Обновления", "ghost", "Проверить новую версию на GitHub")
        self.open_btn = _button("Открыть", "ghost", "Открыть проект .vcut (Ctrl+O)")
        self.save_btn = _button("Сохранить", "", "Сохранить проект (Ctrl+S)")
        self.export_btn = _button("Экспорт MP4", "primary", "Собрать готовое видео (Ctrl+E)")
        self.save_btn.setFixedHeight(36)
        self.export_btn.setFixedHeight(36)
        for btn in (self.settings_btn, self.updates_btn, self.open_btn):
            btn.setFixedHeight(36)
        bar.addWidget(self.settings_btn)
        bar.addWidget(self.updates_btn)
        bar.addWidget(self.open_btn)
        bar.addWidget(self.save_btn)
        bar.addWidget(self.export_btn)
        outer.addLayout(bar)

    def _build_left_panel(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("panel")
        v = QVBoxLayout(frame)
        v.setContentsMargins(15, 15, 15, 14)
        v.setSpacing(9)
        v.addWidget(_section("Медиатека"))

        self.add_video_btn = QPushButton("+   Видео")
        self.add_video_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_video_btn.setFixedHeight(42)
        self.add_video_btn.setToolTip(
            "Добавить видео: первое станет основой V1, следующие сразу лягут поверх на V2, V3… (MP4, MOV, MKV, WEBM…)"
        )
        self.add_video_btn.setStyleSheet(
            "QPushButton { background:#192950; color:#E1EAFF; border:1px solid #304A88; border-radius:10px; "
            "font-size:13px; font-weight:800; padding:8px 12px; }"
            "QPushButton:hover { background:#22386B; border-color:#6187FF; }"
            "QPushButton:pressed { background:#12203F; }"
        )
        v.addWidget(self.add_video_btn)

        audio_row = QHBoxLayout()
        audio_row.setSpacing(7)
        self.add_music_btn = _button("Музыка", "tool", "Добавить музыку на аудиодорожку")
        self.add_voice_btn = _button("Озвучка", "tool", "Добавить готовую озвучку из файла")
        self.add_music_btn.setFixedHeight(34)
        self.add_voice_btn.setFixedHeight(34)
        self.add_music_btn.setToolTip("Добавить музыку на аудиодорожку (MP3, WAV, M4A, FLAC…)")
        self.add_voice_btn.setToolTip("Добавить готовую озвучку из файла — из неё можно сделать субтитры")
        audio_row.addWidget(self.add_music_btn, 1)
        audio_row.addWidget(self.add_voice_btn, 1)
        v.addLayout(audio_row)

        self.record_btn = _button("Записать голос", "record", "Записать свою озвучку прямо в VertCut")
        self.record_btn.setFixedHeight(37)
        v.addWidget(self.record_btn)

        sep = QFrame()
        sep.setObjectName("separator")
        sep.setFrameShape(QFrame.Shape.HLine)
        v.addWidget(sep)
        v.addWidget(_section("Инструменты ИИ"))

        ai_card = QFrame()
        ai_card.setObjectName("card")
        ac = QVBoxLayout(ai_card)
        ac.setContentsMargins(12, 11, 12, 12)
        ac.setSpacing(6)
        t = QLabel("ИИ-нарезка")
        t.setStyleSheet("font-weight:800; font-size:13px;")
        ac.addWidget(t)
        ac.addWidget(_hint("DeepSeek выберет сильные моменты под нужную длину ролика."))
        self.ai_btn = _button("ИИ-нарезка DeepSeek", "ai", "Открыть ИИ-нарезку: выбрать моменты по расшифровке речи")
        self.ai_btn.setFixedHeight(35)
        ac.addWidget(self.ai_btn)
        v.addWidget(ai_card)

        subs_card = QFrame()
        subs_card.setObjectName("card")
        sc = QVBoxLayout(subs_card)
        sc.setContentsMargins(12, 11, 12, 12)
        sc.setSpacing(6)
        t2 = QLabel("Автосубтитры")
        t2.setStyleSheet("font-weight:800; font-size:13px;")
        sc.addWidget(t2)
        sc.addWidget(_hint("Распознаем речь локально. Крупный стиль, активное слово — жёлтым."))
        self.sidebar_recognize_btn = _button("Распознать озвучку", "softAccent", "Распознать речь в выбранном фрагменте озвучки или в первом нераспознанном")
        self.sidebar_recognize_btn.setFixedHeight(35)
        sc.addWidget(self.sidebar_recognize_btn)
        v.addWidget(subs_card)

        v.addStretch(1)

        tips = QFrame()
        tips.setStyleSheet("QFrame { background:#0D1320; border:1px solid #1B2638; border-radius:12px; }")
        tl = QVBoxLayout(tips)
        tl.setContentsMargins(12, 10, 12, 11)
        tl.setSpacing(5)
        tip_title = QLabel("ПОДСКАЗКА")
        tip_title.setStyleSheet("color:#74839D; font-size:9px; font-weight:800; letter-spacing:1.3px; border:none;")
        tl.addWidget(tip_title)
        tip_body = QLabel(
            "Тяните края клипов на таймлайне.<br>"
            "Перетаскивайте субтитр в превью — он так и попадёт в видео."
        )
        tip_body.setStyleSheet("color:#8D9AB2; font-size:10px; border:none; line-height:140%;")
        tip_body.setWordWrap(True)
        tl.addWidget(tip_body)
        v.addWidget(tips)
        return frame

    def _build_preview_panel(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("panel")
        v = QVBoxLayout(frame)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(8)
        header = QHBoxLayout()
        header.setSpacing(8)
        head = QLabel("ПРЕДПРОСМОТР")
        head.setObjectName("previewHeading")
        header.addWidget(head)
        header.addStretch(1)
        self.preview_format_label = QLabel("1080 × 1920  ·  30 FPS")
        self.preview_format_label.setStyleSheet("color:#68778F; font-size:10px; font-weight:700; letter-spacing:0.4px;")
        header.addWidget(self.preview_format_label)
        v.addLayout(header)

        self.preview = PreviewWidget(frame)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        v.addWidget(self.preview, 1)

        transport = QHBoxLayout()
        transport.setSpacing(8)
        self.play_btn = PlayButton(frame)
        transport.addWidget(self.play_btn)
        self.minus_1s_btn = _button("−1 с", "tool", "Назад на 1 секунду")
        self.plus_1s_btn = _button("+1 с", "tool", "Вперёд на 1 секунду")
        self.minus_1s_btn.setFixedHeight(30)
        self.plus_1s_btn.setFixedHeight(30)
        transport.addWidget(self.minus_1s_btn)
        transport.addWidget(self.plus_1s_btn)
        transport.addSpacing(4)
        self.time_current_label = QLabel("00:00.0")
        self.time_current_label.setStyleSheet("font-size:14px; font-weight:800; color:#F4F7FD;")
        self.time_total_label = QLabel(" / 00:00.0")
        self.time_total_label.setStyleSheet("font-size:12px; font-weight:600; color:#7E8CA5;")
        transport.addWidget(self.time_current_label)
        transport.addWidget(self.time_total_label)
        transport.addStretch(1)
        self.drag_hint_label = QLabel("Субтитр можно перетаскивать мышью")
        self.drag_hint_label.setObjectName("hint")
        transport.addWidget(self.drag_hint_label)
        v.addLayout(transport)
        return frame

    def _build_inspector_empty(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(8)
        title = QLabel("Ничего не выбрано")
        title.setStyleSheet("font-size:14px; font-weight:800;")
        v.addWidget(title)
        v.addWidget(_hint("Кликните по клипу на таймлайне, чтобы изменить границы, разделить, склеить или настроить субтитры именно этого фрагмента."))

        card = QFrame()
        card.setObjectName("card")
        cg = QVBoxLayout(card)
        cg.setContentsMargins(12, 10, 12, 11)
        cg.setSpacing(7)
        cg.addWidget(_section("Проект сейчас"))
        grid = QVBoxLayout()
        grid.setSpacing(5)
        self.summary_video = QLabel("Видео: 0 фрагм.")
        self.summary_audio = QLabel("Аудио: 0 фрагм.")
        self.summary_total = QLabel("Итого: 00:00.0")
        for lab in (self.summary_video, self.summary_audio, self.summary_total):
            lab.setStyleSheet("color:#C7D2E6; font-size:11px; font-weight:600;")
            grid.addWidget(lab)
        cg.addLayout(grid)
        v.addWidget(card)

        steps = QLabel(
            f"<span style='color:{ACCENT}; font-weight:800;'>01</span> &nbsp;Добавьте видео в формате 9:16.<br>"
            f"<span style='color:{ACCENT}; font-weight:800;'>02</span> &nbsp;Разделите и обрежьте лишнее.<br>"
            f"<span style='color:{ACCENT}; font-weight:800;'>03</span> &nbsp;Добавьте музыку или запишите голос.<br>"
            f"<span style='color:{ACCENT}; font-weight:800;'>04</span> &nbsp;Распознайте субтитры и подвиньте их.<br>"
            f"<span style='color:{ACCENT}; font-weight:800;'>05</span> &nbsp;Экспортируйте готовый MP4."
        )
        steps.setWordWrap(True)
        steps.setStyleSheet("color:#8D9AB2; font-size:11px; line-height:155%;")
        v.addWidget(steps)
        v.addStretch(1)
        return page

    def _build_trim_grid(self, prefix: str) -> tuple[QDoubleSpinBox, QDoubleSpinBox, QLabel, QPushButton]:
        grid = QHBoxLayout()
        grid.setSpacing(7)
        in_spin = QDoubleSpinBox()
        out_spin = QDoubleSpinBox()
        for spin, label in ((in_spin, "Начало"), (out_spin, "Конец")):
            col = QVBoxLayout()
            col.setSpacing(3)
            cap = QLabel(label)
            cap.setStyleSheet("color:#7E8CA5; font-size:10px; font-weight:700;")
            col.addWidget(cap)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setSuffix(" с")
            spin.setKeyboardTracking(False)
            spin.setFixedWidth(84)
            col.addWidget(spin)
            grid.addLayout(col, 1)
        dur_col = QVBoxLayout()
        dur_col.setSpacing(3)
        cap_d = QLabel("Длительность")
        cap_d.setStyleSheet("color:#7E8CA5; font-size:10px; font-weight:700;")
        dur_col.addWidget(cap_d)
        dur_lab = QLabel("00:00.0")
        dur_lab.setStyleSheet("font-size:12px; font-weight:800; color:#F1F5FC; padding:8px 2px;")
        dur_col.addWidget(dur_lab)
        grid.addLayout(dur_col, 1)
        holder = QWidget()
        holder.setLayout(grid)
        grid.setContentsMargins(0, 0, 0, 0)
        apply_btn = _button("Применить обрезку", "softAccent")
        apply_btn.setFixedHeight(33)
        return in_spin, out_spin, dur_lab, apply_btn, holder

    def _build_inspector_video(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(8)
        self.video_title_label = QLabel("—")
        self.video_title_label.setStyleSheet("font-size:14px; font-weight:800;")
        self.video_title_label.setWordWrap(True)
        v.addWidget(self.video_title_label)
        self.video_path_label = QLabel("")
        self.video_path_label.setObjectName("dim")
        self.video_path_label.setWordWrap(True)
        v.addWidget(self.video_path_label)

        v.addWidget(_section("Границы фрагмента"))
        (self.video_in_spin, self.video_out_spin, self.video_duration_label, self.video_apply_btn, trim_holder) = self._build_trim_grid("video")
        self._video_trim_holder = trim_holder
        v.addWidget(trim_holder)
        v.addWidget(self.video_apply_btn)
        v.addWidget(_hint("Края клипа также можно тянуть прямо на таймлайне. Обрезка не меняет исходный файл."))
        v.addWidget(_section("Звук видео"))
        self.video_source_audio_check = QCheckBox("Звук исходного видео")
        self.video_source_audio_check.setToolTip(
            "Использовать звук этого видео в превью и экспорте. Снимите галочку, чтобы отключить его "
            "(например, после извлечения звука в отдельную озвучку)."
        )
        v.addWidget(self.video_source_audio_check)
        self.extract_audio_btn = _button(
            "Извлечь звук из видео…", "tool",
            "Извлечь звук выбранного фрагмента в WAV: добавить в аудиоряд как озвучку или сохранить файлом",
        )
        v.addWidget(self.extract_audio_btn)
        v.addWidget(_section("Размер и положение видео"))
        self.video_layer_hint = _hint(
            "Для любого видео: тяните его или угловые ручки прямо на превью. Здесь же можно задать "
            "начало (для V2+), размер в % от ширины кадра и центр по X/Y."
        )
        v.addWidget(self.video_layer_hint)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.video_layer_start_spin = QDoubleSpinBox()
        self.video_layer_start_spin.setRange(0.0, 3600.0)
        self.video_layer_start_spin.setDecimals(2)
        self.video_layer_start_spin.setSingleStep(0.1)
        self.video_layer_start_spin.setSuffix(" с")
        self.video_layer_start_spin.setToolTip("Начало наложенного видео на таймлайне")
        self.video_scale_spin = QDoubleSpinBox()
        self.video_scale_spin.setRange(10.0, 200.0)
        self.video_scale_spin.setDecimals(0)
        self.video_scale_spin.setSingleStep(5.0)
        self.video_scale_spin.setSuffix(" %")
        self.video_scale_spin.setToolTip("Ширина наложенного видео относительно ширины кадра (100 % — во всю ширину)")
        self.video_pos_x_spin = QDoubleSpinBox()
        self.video_pos_x_spin.setRange(0.0, 100.0)
        self.video_pos_x_spin.setDecimals(0)
        self.video_pos_x_spin.setSingleStep(1.0)
        self.video_pos_x_spin.setSuffix(" %")
        self.video_pos_x_spin.setToolTip("Центр наложения по горизонтали: 0 % — левый край, 100 % — правый")
        self.video_pos_y_spin = QDoubleSpinBox()
        self.video_pos_y_spin.setRange(0.0, 100.0)
        self.video_pos_y_spin.setDecimals(0)
        self.video_pos_y_spin.setSingleStep(1.0)
        self.video_pos_y_spin.setSuffix(" %")
        self.video_pos_y_spin.setToolTip("Центр наложения по вертикали: 0 % — верх, 100 % — низ")
        for row_index, (caption, widget) in enumerate((
            ("Начало", self.video_layer_start_spin),
            ("Размер", self.video_scale_spin),
            ("Центр X", self.video_pos_x_spin),
            ("Центр Y", self.video_pos_y_spin),
        )):
            label = QLabel(caption)
            label.setObjectName("dim")
            grid.addWidget(label, row_index, 0)
            grid.addWidget(widget, row_index, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)
        self.video_layer_apply_btn = _button(
            "Применить размер и положение", "tool",
            "Применить начало, размер и положение выбранного видео (Ctrl+Z отменит)",
        )
        v.addWidget(self.video_layer_apply_btn)
        sep = QFrame()
        sep.setObjectName("separator")
        sep.setFrameShape(QFrame.Shape.HLine)
        v.addWidget(sep)
        v.addWidget(_section("Действия с фрагментом"))
        self.v_split_btn = _button("Разделить здесь", "tool", "Разрезать выбранный клип в позиции курсора (Ctrl+K)")
        self.v_dup_btn = _button("Дублировать", "tool", "Создать копию фрагмента рядом")
        self.v_delete_btn = _button("Удалить", "danger", "Удалить выбранный фрагмент (Delete)")
        self.v_join_btn = _button("Склеить с предыдущим", "tool", "Склеить соседние части одного исходника, если они непрерывны")
        v.addWidget(self.v_split_btn)
        row = QHBoxLayout()
        row.setSpacing(7)
        row.addWidget(self.v_dup_btn, 1)
        row.addWidget(self.v_delete_btn, 1)
        v.addLayout(row)
        v.addWidget(self.v_join_btn)
        row2 = QHBoxLayout()
        row2.setSpacing(7)
        self.v_left_btn = _button("← Раньше", "tool", "Переместить фрагмент раньше на дорожке")
        self.v_right_btn = _button("Позже →", "tool", "Переместить фрагмент позже на дорожке")
        row2.addWidget(self.v_left_btn, 1)
        row2.addWidget(self.v_right_btn, 1)
        v.addLayout(row2)
        v.addStretch(1)
        return page

    def _build_inspector_audio(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(8)
        top = QHBoxLayout()
        self.audio_title_label = QLabel("—")
        self.audio_title_label.setStyleSheet("font-size:14px; font-weight:800;")
        self.audio_title_label.setWordWrap(True)
        top.addWidget(self.audio_title_label, 1)
        self.audio_kind_label = QLabel("ОЗВУЧКА")
        self.audio_kind_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.audio_kind_label.setFixedHeight(21)
        self.audio_kind_label.setStyleSheet("background:#3A1B2D; color:#FFB4D0; border-radius:6px; padding:2px 7px; font-size:9px; font-weight:800;")
        top.addWidget(self.audio_kind_label, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(top)
        self.audio_path_label = QLabel("")
        self.audio_path_label.setObjectName("dim")
        self.audio_path_label.setWordWrap(True)
        v.addWidget(self.audio_path_label)

        v.addWidget(_section("Границы фрагмента"))
        (self.audio_in_spin, self.audio_out_spin, self.audio_duration_label, self.audio_apply_btn, trim_holder) = self._build_trim_grid("audio")
        self._audio_trim_holder = trim_holder
        v.addWidget(trim_holder)
        v.addWidget(self.audio_apply_btn)
        v.addWidget(_section("Размещение на таймлайне"))
        start_row = QHBoxLayout()
        start_row.setSpacing(8)
        audio_start_label = QLabel("Начало")
        audio_start_label.setObjectName("dim")
        start_row.addWidget(audio_start_label)
        self.audio_start_spin = QDoubleSpinBox()
        self.audio_start_spin.setRange(0.0, 3600.0)
        self.audio_start_spin.setDecimals(2)
        self.audio_start_spin.setSingleStep(0.1)
        self.audio_start_spin.setSuffix(" с")
        self.audio_start_spin.setToolTip(
            "С какого момента таймлайна начинается этот аудиофрагмент. "
            "Звуковые дорожки воспроизводятся параллельно."
        )
        start_row.addWidget(self.audio_start_spin, 1)
        self.audio_start_apply_btn = _button("Применить начало", "tool")
        v.addLayout(start_row)
        v.addWidget(self.audio_start_apply_btn)
        v.addWidget(_hint("Каждый новый звук добавляется на отдельную дорожку A1, A2, A3…; дорожки звучат одновременно."))

        sep = QFrame()
        sep.setObjectName("separator")
        sep.setFrameShape(QFrame.Shape.HLine)
        v.addWidget(sep)
        v.addWidget(_section("Субтитры из этого фрагмента"))
        self.audio_cc_check = QCheckBox("Субтитры этого фрагмента")
        v.addWidget(self.audio_cc_check)
        self.audio_cc_info = QLabel("Субтитры ещё не распознаны.")
        self.audio_cc_info.setWordWrap(True)
        self.audio_cc_info.setStyleSheet("color:#8795AD; font-size:11px;")
        v.addWidget(self.audio_cc_info)
        self.recognize_btn = _button("Распознать субтитры", "softAccent", "Локально распознать речь в этом фрагменте (faster-whisper small)")
        v.addWidget(self.recognize_btn)
        v.addWidget(_hint("У каждой части аудио свой переключатель. Разрежьте озвучку — субтитры можно оставить только на нужных кусках."))

        sep2 = QFrame()
        sep2.setObjectName("separator")
        sep2.setFrameShape(QFrame.Shape.HLine)
        v.addWidget(sep2)
        v.addWidget(_section("Действия с фрагментом"))
        self.a_split_btn = _button("Разделить здесь", "tool")
        self.a_dup_btn = _button("Дублировать", "tool")
        self.a_delete_btn = _button("Удалить", "danger")
        self.a_join_btn = _button("Склеить с предыдущим", "tool")
        v.addWidget(self.a_split_btn)
        row = QHBoxLayout()
        row.setSpacing(7)
        row.addWidget(self.a_dup_btn, 1)
        row.addWidget(self.a_delete_btn, 1)
        v.addLayout(row)
        v.addWidget(self.a_join_btn)
        row2 = QHBoxLayout()
        row2.setSpacing(7)
        self.a_left_btn = _button("← Раньше", "tool")
        self.a_right_btn = _button("Позже →", "tool")
        row2.addWidget(self.a_left_btn, 1)
        row2.addWidget(self.a_right_btn, 1)
        v.addLayout(row2)
        v.addStretch(1)
        return page

    def _build_inspector_panel(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("panel")
        frame.setFixedWidth(304)
        v = QVBoxLayout(frame)
        v.setContentsMargins(14, 15, 14, 14)
        v.setSpacing(9)
        v.addWidget(_section("Свойства"))
        self.inspector_stack = QStackedWidget()
        self.inspector_stack.addWidget(self._build_inspector_empty())
        self.inspector_stack.addWidget(self._build_inspector_video())
        self.inspector_stack.addWidget(self._build_inspector_audio())
        self.inspector_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.inspector_scroll = QScrollArea()
        self.inspector_scroll.setWidgetResizable(True)
        self.inspector_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inspector_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.inspector_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; } "
            "QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.inspector_scroll.setWidget(self.inspector_stack)
        v.addWidget(self.inspector_scroll, 1)

        sub_card = QFrame()
        sub_card.setObjectName("card")
        sv = QVBoxLayout(sub_card)
        sv.setContentsMargins(12, 11, 12, 11)
        sv.setSpacing(7)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(_section("Субтитры"))
        row.addStretch(1)
        self.global_cc_check = QCheckBox("Показ в видео")
        self.global_cc_check.setObjectName("switch")
        self.global_cc_check.setToolTip("Глобально включить или выключить субтитры в превью и готовом видео")
        row.addWidget(self.global_cc_check)
        sv.addLayout(row)
        self.subtitle_info_label = QLabel("Субтитры ещё не распознаны")
        self.subtitle_info_label.setWordWrap(True)
        self.subtitle_info_label.setStyleSheet("color:#8795AD; font-size:11px;")
        sv.addWidget(self.subtitle_info_label)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.style_btn = _button("Стиль и позиция…", "tool", "Настроить размер, цвета, обводку и позицию субтитров")
        self.reset_pos_btn = _button("Сброс позиции", "ghost", "Вернуть субтитры к позиции 50% / 74%")
        self.reset_pos_btn.setStyleSheet("font-size:10px; padding:5px 4px;")
        buttons.addWidget(self.style_btn, 1)
        buttons.addWidget(self.reset_pos_btn)
        sv.addLayout(buttons)
        sv.addWidget(_hint("Перетаскивайте субтитр мышью в превью — позиция сохранится в проекте и готовом видео."))
        v.addWidget(sub_card)
        return frame

    def _chip(self) -> QLabel:
        lab = QLabel("")
        lab.setTextFormat(Qt.TextFormat.RichText)
        lab.setStyleSheet(
            "background:#131A29; border:1px solid #222D42; border-radius:8px; padding:5px 9px; "
            "color:#C9D4E8; font-size:11px; font-weight:700;"
        )
        return lab

    def _build_timeline_section(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(6)
        header = QHBoxLayout()
        header.setSpacing(6)
        header.setContentsMargins(2, 0, 2, 0)
        header.addWidget(_section("Таймлайн"))
        header.addSpacing(4)
        self.chip_video = self._chip()
        self.chip_audio = self._chip()
        self.chip_total = self._chip()
        header.addWidget(self.chip_video)
        header.addWidget(self.chip_audio)
        header.addWidget(self.chip_total)
        header.addStretch(1)
        self.undo_btn = _button("Отменить", "tool", "Отменить последнее действие (Ctrl+Z)")
        self.redo_btn = _button("Повторить", "tool", "Повторить отменённое действие (Ctrl+Shift+Z / Ctrl+Y)")
        self.undo_btn.setFixedHeight(30)
        self.redo_btn.setFixedHeight(30)
        header.addWidget(self.undo_btn)
        header.addWidget(self.redo_btn)
        sep = QFrame()
        sep.setObjectName("vline")
        sep.setFixedHeight(22)
        header.addWidget(sep)
        self.btn_split = _button("Разделить", "tool", "Разрезать выбранный клип в позиции курсора (Ctrl+K)")
        self.btn_delete = _button("Удалить", "tool", "Удалить выбранный фрагмент (Delete)")
        self.btn_join = _button("Склеить", "tool", "Склеить выбранный клип с предыдущим, если они — части одного исходника")
        for b in (self.btn_split, self.btn_delete, self.btn_join):
            b.setFixedHeight(30)
            header.addWidget(b)
        sep2 = QFrame()
        sep2.setObjectName("vline")
        sep2.setFixedHeight(22)
        header.addWidget(sep2)
        self.zoom_out_btn = _button("−", "icon", "Уменьшить масштаб таймлайна")
        self.zoom_in_btn = _button("+", "icon", "Увеличить масштаб таймлайна")
        self.zoom_out_btn.setFixedSize(30, 30)
        self.zoom_in_btn.setFixedSize(30, 30)
        self.fit_btn = _button("По ширине", "tool", "Показать весь таймлайн по ширине окна")
        self.fit_btn.setFixedHeight(30)
        header.addWidget(self.zoom_out_btn)
        header.addWidget(self.zoom_in_btn)
        header.addWidget(self.fit_btn)
        box.addLayout(header)
        self.timeline = TimelinePanel()
        box.addWidget(self.timeline)
        return box

    # ================================================================
    # Сигналы и горячие клавиши
    # ================================================================
    def _bind_signals(self) -> None:
        self.project_name_edit.editingFinished.connect(self._on_project_name_edited)
        self.settings_btn.clicked.connect(self._open_settings)
        self.updates_btn.clicked.connect(self._manual_check_updates)
        self.open_btn.clicked.connect(self._open_project_dialog)
        self.save_btn.clicked.connect(self._save_project)
        self.export_btn.clicked.connect(self._export_dialog)

        self.add_video_btn.clicked.connect(self._add_videos_dialog)
        self.add_music_btn.clicked.connect(lambda: self._add_audio_dialog("music"))
        self.add_voice_btn.clicked.connect(lambda: self._add_audio_dialog("voice"))
        self.record_btn.clicked.connect(self._record_voice)
        self.ai_btn.clicked.connect(self._ai_cut_dialog)
        self.sidebar_recognize_btn.clicked.connect(self._recognize_from_sidebar)

        self.play_btn.clicked.connect(self._toggle_play)
        self.minus_1s_btn.clicked.connect(lambda: self._seek_to(self.current_time - 1.0))
        self.plus_1s_btn.clicked.connect(lambda: self._seek_to(self.current_time + 1.0))
        self.preview.captionEditStarted.connect(self._on_preview_caption_started)
        self.preview.captionMoved.connect(self._on_preview_caption_moved)
        self.preview.captionEditFinished.connect(self._on_preview_caption_finished)
        self.preview.videoSelected.connect(self._on_preview_video_selected)
        self.preview.videoEditStarted.connect(self._on_preview_video_edit_started)
        self.preview.videoTransformChanged.connect(self._on_preview_video_transform_changed)
        self.preview.videoEditFinished.connect(self._on_preview_video_edit_finished)

        self.global_cc_check.toggled.connect(self._on_global_cc_toggled)
        self.style_btn.clicked.connect(self._edit_subtitle_style)
        self.reset_pos_btn.clicked.connect(self._reset_subtitle_position)

        self.video_apply_btn.clicked.connect(lambda: self._apply_trim("video"))
        self.audio_apply_btn.clicked.connect(lambda: self._apply_trim("audio"))
        self.video_in_spin.valueChanged.connect(self._on_trim_spin_changed)
        self.video_out_spin.valueChanged.connect(self._on_trim_spin_changed)
        self.audio_in_spin.valueChanged.connect(self._on_trim_spin_changed)
        self.audio_out_spin.valueChanged.connect(self._on_trim_spin_changed)
        self.audio_cc_check.toggled.connect(self._on_audio_cc_toggled)
        self.recognize_btn.clicked.connect(self._recognize_selected)
        self.video_source_audio_check.toggled.connect(self._on_video_source_audio_toggled)
        self.extract_audio_btn.clicked.connect(self._extract_audio_from_selected)
        self.video_layer_apply_btn.clicked.connect(self._apply_video_layer)
        self.audio_start_apply_btn.clicked.connect(self._apply_audio_start)

        self.v_split_btn.clicked.connect(self._split_selected)
        self.v_delete_btn.clicked.connect(self._delete_selected)
        self.v_dup_btn.clicked.connect(self._duplicate_selected)
        self.v_join_btn.clicked.connect(self._join_selected)
        self.v_left_btn.clicked.connect(lambda: self._reorder_selected(-1))
        self.v_right_btn.clicked.connect(lambda: self._reorder_selected(1))
        self.a_split_btn.clicked.connect(self._split_selected)
        self.a_delete_btn.clicked.connect(self._delete_selected)
        self.a_dup_btn.clicked.connect(self._duplicate_selected)
        self.a_join_btn.clicked.connect(self._join_selected)
        self.a_left_btn.clicked.connect(lambda: self._reorder_selected(-1))
        self.a_right_btn.clicked.connect(lambda: self._reorder_selected(1))

        self.undo_btn.clicked.connect(self._undo)
        self.redo_btn.clicked.connect(self._redo)
        self.btn_split.clicked.connect(self._split_selected)
        self.btn_delete.clicked.connect(self._delete_selected)
        self.btn_join.clicked.connect(self._join_selected)
        self.zoom_out_btn.clicked.connect(self.timeline.zoom_out)
        self.zoom_in_btn.clicked.connect(self.timeline.zoom_in)
        self.fit_btn.clicked.connect(self.timeline.fit_to_width)

        canvas = self.timeline.canvas
        canvas.seekRequested.connect(self._on_timeline_seek)
        canvas.selectionChanged.connect(self._on_timeline_selection)
        canvas.editStarted.connect(self._on_timeline_edit_started)
        canvas.editFinished.connect(self._on_timeline_edit_finished)
        canvas.modelChanged.connect(self._on_timeline_model_changed)
        canvas.message.connect(lambda s: self.statusBar().showMessage(s, 5000))

    def _add_shortcut(self, keys: str, handler) -> None:
        shortcut = QShortcut(QKeySequence(keys), self)
        shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        shortcut.activated.connect(handler)
        self._shortcuts.append(shortcut)

    def _bind_shortcuts(self) -> None:
        self._add_shortcut("Ctrl+Z", self._undo)
        self._add_shortcut("Ctrl+Shift+Z", self._redo)
        self._add_shortcut("Ctrl+Y", self._redo)
        self._add_shortcut("Ctrl+S", self._save_project)
        self._add_shortcut("Ctrl+Shift+S", self._save_project_as)
        self._add_shortcut("Ctrl+O", self._open_project_dialog)
        self._add_shortcut("Ctrl+N", self._new_project)
        self._add_shortcut("Ctrl+E", self._export_dialog)
        self._add_shortcut("Ctrl+K", self._shortcut_split)
        self._add_shortcut("Space", self._shortcut_space)
        self._add_shortcut("Delete", self._shortcut_delete)
        self._add_shortcut("Ctrl+0", self.timeline.fit_to_width)
        self._add_shortcut("Ctrl+=", self.timeline.zoom_in)
        self._add_shortcut("Ctrl+-", self.timeline.zoom_out)

    def _typing_focus(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox))

    def _shortcut_split(self) -> None:
        if self._typing_focus():
            return
        self._split_selected()

    def _shortcut_delete(self) -> None:
        if self._typing_focus():
            return
        self._delete_selected()

    def _shortcut_space(self) -> None:
        fw = QApplication.focusWidget()
        if isinstance(fw, QLineEdit):
            fw.insert(" ")
            return
        if isinstance(fw, (QPlainTextEdit, QTextEdit)):
            fw.insertPlainText(" ")
            return
        if isinstance(fw, QAbstractSpinBox):
            return
        if isinstance(fw, QAbstractButton) and fw is not self.play_btn:
            fw.click()
            return
        self._toggle_play()

    def _initial_layout(self) -> None:
        self.timeline.canvas._notify_scroll_range()
        self._refresh_preview()
        self.preview.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.preview.setFocus()

    # ================================================================
    # Обновление интерфейса
    # ================================================================
    def _update_window_title(self) -> None:
        mark = " •" if self.dirty else ""
        self.setWindowTitle(f"{self.project.name}{mark} — {APP_NAME}")
        if self.project_name_edit.text() != self.project.name:
            self.project_name_edit.blockSignals(True)
            self.project_name_edit.setText(self.project.name)
            self.project_name_edit.blockSignals(False)

    def _refresh_all(self) -> None:
        if self.selected_id and not self.project.find(self.selected_id):
            self.selected_id = ""
        self.current_time = max(0.0, min(self.current_time, self.project.duration))
        canvas = self.timeline.canvas
        canvas.project = self.project
        canvas.selected_id = self.selected_id
        canvas.playhead = self.current_time
        canvas.refresh()
        self.preview.set_project(self.project)
        self.preview.set_time(self.current_time)
        self._sync_inspector()
        self._update_durations()
        self._update_action_states()
        self._update_window_title()
        self._refresh_preview()
        if hasattr(self, "_proxy_timer"):
            self._proxy_timer.start()

    def _update_durations(self) -> None:
        p = self.project
        vcount = len(p.video_clips)
        acount = len(p.audio_clips)
        self.chip_video.setText(f'<span style="color:#8FA9FF;">ВИДЕО</span>&nbsp; {fmt_time(p.video_duration)}')
        self.chip_audio.setText(f'<span style="color:#FF96BD;">АУДИО</span>&nbsp; {fmt_time(p.audio_duration)}')
        self.chip_total.setText(f'<span style="color:{ACCENT};">ИТОГО</span>&nbsp; {fmt_time(p.duration)}')
        vtracks = p.video_track_count
        atracks = p.audio_track_count
        self.summary_video.setText(
            f"Видео: {vcount} фрагм. · {vtracks} {_plural_tracks(vtracks)} · {fmt_time(p.video_duration)}"
        )
        self.summary_audio.setText(
            f"Аудио: {acount} фрагм. · {atracks} {_plural_tracks(atracks)} · {fmt_time(p.audio_duration)}"
        )
        self.summary_total.setText(f"Итого: {fmt_time(p.duration)}")
        self.time_current_label.setText(fmt_time(self.current_time))
        self.time_total_label.setText(f" / {fmt_time(p.duration)}")

        total_phrases = 0
        for clip in p.audio_clips:
            for cap in clip.captions:
                if cap.end > clip.in_point + 0.001 and cap.start < clip.out_point - 0.001:
                    total_phrases += 1
        active_count = len(p.timeline_captions())
        if total_phrases == 0:
            self.subtitle_info_label.setText("Субтитры ещё не распознаны. Выберите озвучку и нажмите «Распознать субтитры».")
        elif not p.subtitles_enabled:
            self.subtitle_info_label.setText(f"Показ выключен · распознано фраз: {total_phrases}")
        elif active_count == 0:
            self.subtitle_info_label.setText("Субтитры выключены на всех фрагментах аудио. Включите нужные в свойствах фрагмента.")
        else:
            self.subtitle_info_label.setText(f"Активно фраз: {active_count} из {total_phrases}. Общий показ включён.")
        # Описание формата
        self.preview_format_label.setText(f"{p.width} × {p.height}  ·  {p.fps} FPS")
        self._update_transport_labels()

    def _update_transport_labels(self) -> None:
        self.time_current_label.setText(fmt_time(self.current_time))
        self.time_total_label.setText(f" / {fmt_time(self.project.duration)}")

    def _sync_inspector(self) -> None:
        found = self.project.find(self.selected_id) if self.selected_id else None
        self._syncing_inspector = True
        try:
            self.global_cc_check.blockSignals(True)
            self.global_cc_check.setChecked(bool(self.project.subtitles_enabled))
            self.global_cc_check.blockSignals(False)
            if not found:
                self.inspector_stack.setCurrentIndex(0)
                self.audio_cc_check.blockSignals(True)
                self.audio_cc_check.setChecked(False)
                self.audio_cc_check.blockSignals(False)
                self.preview.set_selected_clip("")
                return
            track, index, clip = found
            self.preview.set_selected_clip(clip.id if track == "video" else "")
            if track == "video":
                self.inspector_stack.setCurrentIndex(1)
                prefix = f"V{clip.track + 1} · наложение\n" if clip.track > 0 else ""
                self.video_title_label.setText(prefix + (clip.title or "Видео"))
                self.video_path_label.setText(self._short_path(clip.path))
                self.video_path_label.setToolTip(clip.path)
                src = max(0.0, clip.source_duration)
                self.video_in_spin.blockSignals(True)
                self.video_out_spin.blockSignals(True)
                self.video_in_spin.setRange(0.0, max(0.0, src - MIN_CLIP_DURATION))
                self.video_out_spin.setRange(MIN_CLIP_DURATION, src)
                self.video_in_spin.setValue(clip.in_point)
                self.video_out_spin.setValue(clip.out_point)
                self.video_in_spin.blockSignals(False)
                self.video_out_spin.blockSignals(False)
                self.video_duration_label.setText(fmt_time(clip.duration))
                self.video_source_audio_check.blockSignals(True)
                self.video_source_audio_check.setChecked(not bool(clip.mute_source_audio))
                self.video_source_audio_check.blockSignals(False)
                self.video_source_audio_check.setEnabled(True)
                self.video_layer_start_spin.blockSignals(True)
                self.video_scale_spin.blockSignals(True)
                self.video_pos_x_spin.blockSignals(True)
                self.video_pos_y_spin.blockSignals(True)
                self.video_layer_start_spin.setValue(clip.start)
                self.video_scale_spin.setValue(clip.scale * 100.0)
                self.video_pos_x_spin.setValue(clip.x * 100.0)
                self.video_pos_y_spin.setValue(clip.y * 100.0)
                self.video_layer_start_spin.blockSignals(False)
                self.video_scale_spin.blockSignals(False)
                self.video_pos_x_spin.blockSignals(False)
                self.video_pos_y_spin.blockSignals(False)
                self.video_layer_start_spin.setEnabled(True)
                self.video_scale_spin.setEnabled(True)
                self.video_pos_x_spin.setEnabled(True)
                self.video_pos_y_spin.setEnabled(True)
                self.video_layer_apply_btn.setEnabled(True)
                self.video_layer_apply_btn.setText("Применить размер и положение")
                role = f"V{clip.track + 1}" + (" (поверх)" if clip.track > 0 else " (основа)")
                self.video_layer_hint.setText(
                    f"Видео {role}: начало {fmt_time(clip.start)}, размер {clip.scale * 100:.0f} %, "
                    f"центр ({clip.x * 100:.0f} %, {clip.y * 100:.0f} %). Тяните видео или углы прямо на превью, "
                    "либо задайте начало, размер и центр здесь. Клип можно перетаскивать по таймлайну "
                    "вперёд/назад и на другую видеодорожку."
                )
            else:
                self.inspector_stack.setCurrentIndex(2)
                self.audio_title_label.setText(clip.title or "Аудио")
                self.audio_title_label.setToolTip(clip.title or "")
                self.audio_path_label.setText(self._short_path(clip.path))
                self.audio_path_label.setToolTip(clip.path)
                src = max(0.0, clip.source_duration)
                self.audio_in_spin.blockSignals(True)
                self.audio_out_spin.blockSignals(True)
                self.audio_in_spin.setRange(0.0, max(0.0, src - MIN_CLIP_DURATION))
                self.audio_out_spin.setRange(MIN_CLIP_DURATION, src)
                self.audio_in_spin.setValue(clip.in_point)
                self.audio_out_spin.setValue(clip.out_point)
                self.audio_in_spin.blockSignals(False)
                self.audio_out_spin.blockSignals(False)
                self.audio_duration_label.setText(fmt_time(clip.duration))
                self.audio_start_spin.setValue(clip.start)
                self.audio_start_spin.setEnabled(True)
                is_voice = clip.is_voice
                self.audio_kind_label.setText("ОЗВУЧКА" if is_voice else "МУЗЫКА")
                if is_voice:
                    self.audio_kind_label.setStyleSheet("background:#3A1B2D; color:#FFB4D0; border-radius:6px; padding:2px 7px; font-size:9px; font-weight:800;")
                else:
                    self.audio_kind_label.setStyleSheet("background:#123A34; color:#8BE7D0; border-radius:6px; padding:2px 7px; font-size:9px; font-weight:800;")
                self.audio_kind_label.setToolTip(f"Дорожка A{clip.track + 1}")
                self.audio_cc_check.blockSignals(True)
                self.audio_cc_check.setChecked(bool(clip.captions_enabled))
                self.audio_cc_check.blockSignals(False)
                count = clip.caption_count()
                if count == 0:
                    self.audio_cc_check.setText("Субтитры этого фрагмента")
                    self.recognize_btn.setText("Распознать субтитры")
                    self.audio_cc_info.setText("Субтитры ещё не распознаны." if is_voice else "Это музыка. Распознавание речи можно запустить вручную, если в треке есть голос.")
                else:
                    self.audio_cc_check.setText("Субтитры этого фрагмента")
                    self.recognize_btn.setText("Распознать заново")
                    state = "включены" if clip.captions_enabled else "выключены"
                    extra = "" if self.project.subtitles_enabled else " · общий показ выключен"
                    self.audio_cc_info.setText(f"Распознано фраз: {count} · субтитры фрагмента {state}{extra}.")
        finally:
            self._syncing_inspector = False
            self._update_action_states()

    def _short_path(self, path: str, max_len: int = 46) -> str:
        name = Path(path).name
        parent = str(Path(path).parent)
        if len(parent) > 28:
            parent = "…" + parent[-27:]
        text = f"{name}\n{parent}"
        return text

    def _update_action_states(self) -> None:
        found = self.project.find(self.selected_id) if self.selected_id else None
        track = found[0] if found else ""
        clip = found[2] if found else None
        can_undo = bool(self.undo_stack)
        can_redo = bool(self.redo_stack)
        self.undo_btn.setEnabled(can_undo)
        self.redo_btn.setEnabled(can_redo)
        self.btn_delete.setEnabled(clip is not None)
        self.btn_split.setEnabled(bool(self.project.video_clips or self.project.audio_clips))
        join_ok = bool(clip is not None and can_join_with_previous(self.project, clip.id))
        self.btn_join.setEnabled(join_ok)
        if track == "video":
            self.v_delete_btn.setEnabled(True)
            self.v_dup_btn.setEnabled(True)
            self.v_split_btn.setEnabled(True)
            self.v_join_btn.setEnabled(join_ok)
            idx = found[1]
            self.v_left_btn.setEnabled(idx > 0 and clip.track == 0)
            self.v_right_btn.setEnabled(idx < len(self.project.video_clips) - 1 and clip.track == 0)
            self.video_apply_btn.setEnabled(self._trim_dirty("video", clip))
            self.video_source_audio_check.setEnabled(True)
            self.extract_audio_btn.setEnabled(True)
        elif track == "audio":
            self.a_delete_btn.setEnabled(True)
            self.a_dup_btn.setEnabled(True)
            self.a_split_btn.setEnabled(True)
            self.a_join_btn.setEnabled(join_ok)
            idx = found[1]
            self.a_left_btn.setEnabled(idx > 0 and clip.track == 0)
            self.a_right_btn.setEnabled(idx < len(self.project.audio_clips) - 1 and clip.track == 0)
            self.audio_apply_btn.setEnabled(self._trim_dirty("audio", clip))
            self.audio_cc_check.setEnabled(True)
            self.recognize_btn.setEnabled(True)
        if track != "video":
            self.video_apply_btn.setEnabled(False)
            self.video_source_audio_check.setEnabled(False)
            self.extract_audio_btn.setEnabled(False)
        if track != "audio":
            self.audio_apply_btn.setEnabled(False)

    def _trim_dirty(self, track: str, clip) -> bool:
        if track == "video":
            in_spin, out_spin = self.video_in_spin, self.video_out_spin
        else:
            in_spin, out_spin = self.audio_in_spin, self.audio_out_spin
        return abs(in_spin.value() - clip.in_point) > 0.006 or abs(out_spin.value() - clip.out_point) > 0.006

    def _on_trim_spin_changed(self, *args) -> None:
        if self._syncing_inspector:
            return
        found = self.project.find(self.selected_id) if self.selected_id else None
        if not found:
            return
        track, _, clip = found
        if track == "video":
            try:
                dur = max(0.0, self.video_out_spin.value() - self.video_in_spin.value())
                self.video_duration_label.setText(fmt_time(dur))
            except Exception:  # noqa: BLE001
                pass
        elif track == "audio":
            try:
                dur = max(0.0, self.audio_out_spin.value() - self.audio_in_spin.value())
                self.audio_duration_label.setText(fmt_time(dur))
            except Exception:  # noqa: BLE001
                pass
        self._update_action_states()

    def _current_proxy_fp(self) -> str:
        from ..preview_proxy import proxy_fingerprint

        return proxy_fingerprint(self.project)

    def _refresh_preview(self) -> None:
        """Показать актуальный кадр: из готового прокси (быстро) или одиночный из исходника."""
        self.preview.set_project(self.project)
        self.preview.set_time(self.current_time)
        if not self.project.video_clips:
            self._latest_frame_gen = -1
            self._latest_proxy_frame_gen = -1
            self._still_source = ""
            self.preview.clear_live_layers()
            self.preview.clear_frame("Добавьте видео")
            return
        self._request_still_frame()

    def _request_frame_soon(self) -> None:
        self._request_still_frame()

    def _request_still_frame(self) -> None:
        """Запросить точный одиночный кадр в позиции курсора для паузы/перемотки."""
        if not self.project.video_clips:
            self._latest_frame_gen = -1
            self._latest_proxy_frame_gen = -1
            self._still_source = ""
            self.preview.clear_frame("Добавьте видео")
            return
        if self._playing:
            return
        fp = self._current_proxy_fp()
        target = min(self.current_time, max(0.0, self.project.duration - 0.001))
        if self._proxy_ready_fp == fp and self._proxy_ready_path and Path(self._proxy_ready_path).exists():
            # Кадры готового прокси читаются через PyAV за десятки миллисекунд в отдельном
            # пуле: долгий кадр из исходника не задерживает перемотку.
            self._still_source = "proxy"
            self._frame_loader.cancel_pending()
            self.preview.clear_live_layers()
            self._latest_proxy_frame_gen = self._proxy_frame_loader.request(
                self.project, target, 360, 640, proxy_path=self._proxy_ready_path,
            )
            return
        # Прокси для текущего состояния ещё не готов (например, после изменения
        # размера/положения длинного ролика). Собираем быстрый статичный композит
        # из кадров исходников с актуальной геометрией — без ожидания ffmpeg-прокси.
        self._still_source = "live"
        self._proxy_frame_loader.cancel_pending()
        self._request_live_layers(target)

    def _collect_live_layers(self, project: Project, at: float) -> dict:
        """Фоновый сбор кадров исходников для быстрого композита (без Qt)."""
        from ..preview_proxy import extract_source_frame

        frames: dict[str, bytes] = {}
        aspects: dict[str, float] = {}
        for clip in project.video_clips:
            if not (clip.start - 1e-6 <= at < clip.start + clip.duration):
                continue
            try:
                if not clip.path or not Path(clip.path).is_file():
                    continue
                source_time = clip.in_point + (at - clip.start)
                source_time = max(clip.in_point, min(clip.out_point - 0.001, source_time))
                data, width, height = extract_source_frame(clip.path, source_time, max_side=640)
                if data and width > 0 and height > 0:
                    frames[clip.id] = data
                    aspects[clip.id] = float(width) / float(height)
            except Exception:  # noqa: BLE001
                continue
        return {"frames": frames, "aspects": aspects}

    def _request_live_layers(self, at: float) -> None:
        if not self.project.video_clips:
            self.preview.clear_live_layers()
            return
        at = max(0.0, min(float(at), self.project.duration))
        self._live_generation += 1
        self._live_pending = (self._live_generation, at)
        self._pump_live_requests()

    def _pump_live_requests(self) -> None:
        if self._live_worker is not None or self._live_pending is None:
            return
        token, at = self._live_pending
        self._live_pending = None
        project_copy = self.project.clone()
        worker = TaskThread(
            lambda: self._collect_live_layers(project_copy, at),
            pass_progress=False, parent=self, quiet_errors=True,
        )
        self._live_worker = worker
        self._track_thread(worker)
        worker.succeeded.connect(
            lambda result, w=worker, t=token, a=at: self._on_live_layers_ready(w, t, a, result)
        )
        worker.failed.connect(
            lambda error, w=worker, t=token: self._on_live_layers_failed(w, t, error)
        )
        worker.start()

    def _on_live_layers_ready(self, worker: TaskThread, token: int, at: float, result) -> None:
        if self._live_worker is worker:
            self._live_worker = None
        if (
            token == self._live_generation
            and abs(at - self.current_time) < 0.08
            and isinstance(result, dict)
        ):
            images: dict[str, QImage] = {}
            for clip_id, data in (result.get("frames") or {}).items():
                image = QImage()
                if data and image.loadFromData(data):
                    images[clip_id] = image
            if images:
                self.preview.set_live_layers(images, result.get("aspects") or {}, at)
        self._pump_live_requests()

    def _on_live_layers_failed(self, worker: TaskThread, token: int, error: str) -> None:
        if self._live_worker is worker:
            self._live_worker = None
        self._pump_live_requests()

    def _on_frame_loaded(self, generation: int, image) -> None:
        if generation != self._latest_frame_gen:
            return
        if self._still_source != "source":
            return
        if self._playing:
            return
        self.preview.set_frame(image, self.current_time, loading=False)

    def _on_proxy_frame_loaded(self, generation: int, image) -> None:
        if generation != self._latest_proxy_frame_gen:
            return
        if self._still_source != "proxy":
            return
        if self._playing:
            return
        self.preview.set_frame(image, self.current_time, loading=False)

    # ================================================================
    # Курсор, выбор, воспроизведение и прокси-превью
    # ================================================================
    def _on_timeline_seek(self, t: float) -> None:
        self.current_time = max(0.0, min(float(t), self.project.duration))
        self.preview.set_time(self.current_time)
        self._update_transport_labels()
        if self._playing:
            self._seek_proxy_player(self.current_time)
        else:
            self._request_still_frame()

    def _seek_to(self, t: float, ensure_visible: bool = True) -> None:
        self.current_time = max(0.0, min(float(t), self.project.duration))
        self.timeline.canvas.set_playhead(self.current_time, ensure_visible=ensure_visible)
        self.preview.set_time(self.current_time)
        self._update_transport_labels()
        if self._playing:
            self._seek_proxy_player(self.current_time)
        else:
            self._request_still_frame()

    def _on_timeline_selection(self, clip_id: str) -> None:
        self.selected_id = clip_id if clip_id and self.project.find(clip_id) else ""
        self._sync_inspector()
        self._update_action_states()
        QTimer.singleShot(0, self._reveal_overlay_controls)

    def _reveal_overlay_controls(self) -> None:
        """При выборе наложенного видео прокрутить свойства к полям размера/положения."""
        found = self._selected_clip()
        if found and found[0] == "video" and found[2].track > 0:
            self.inspector_scroll.ensureWidgetVisible(self.video_layer_apply_btn, 24, 24)

    def _seek_proxy_player(self, t: float) -> None:
        player = self._preview_player
        if player is None:
            return
        fp = self._current_proxy_fp()
        if self._proxy_loaded_fp != fp:
            return
        duration = self.project.duration
        ms = int(max(0.0, min(float(t), max(0.0, duration - 0.01))) * 1000)
        self._player_seek_skip_until = time.monotonic() + 0.35
        try:
            player.setPosition(ms)
        except Exception:  # noqa: BLE001
            pass

    def _toggle_play(self) -> None:
        if self._playing:
            self._pause_playback()
            return
        duration = self.project.duration
        if duration <= 0.05:
            self.statusBar().showMessage("Сначала добавьте видео или аудио.", 3000)
            return
        if not self.project.video_clips:
            self.statusBar().showMessage("Для воспроизведения добавьте видео.", 3000)
            return
        if self.current_time >= duration - 0.03:
            self.current_time = 0.0
            self.timeline.canvas.set_playhead(0.0)
            self.preview.set_time(0.0)
            self._request_still_frame()
        self._playing = True
        self.play_btn.set_playing(True)
        self.preview.set_playing(True)
        fp = self._current_proxy_fp()
        if (
            self._proxy_loaded_fp == fp and self._proxy_ready_fp == fp
            and self._proxy_ready_path and Path(self._proxy_ready_path).exists()
        ):
            self._start_proxy_playback()
            return
        # Прокси ещё не готов: запускаем/продолжаем его сборку и начнём воспроизведение,
        # как только он загрузится. Пользователь может нажать Play ещё раз, чтобы отменить ожидание.
        if self._proxy_failed_fp == fp:
            self._proxy_failed_fp = ""
        self.statusBar().showMessage("Готовим плавное превью…", 4000)
        self._proxy_timer.stop()
        self._start_proxy_build()

    def _start_proxy_playback(self) -> None:
        player = self._preview_player
        if player is None:
            return
        duration = self.project.duration
        t = min(self.current_time, max(0.0, duration - 0.02))
        self._player_seek_skip_until = time.monotonic() + 0.4
        try:
            player.setPosition(max(0, int(t * 1000)))
            player.play()
            self._play_timer.start()
            self.statusBar().showMessage("Воспроизведение", 1800)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._playing = False
            self._play_timer.stop()
            self.play_btn.set_playing(False)
            self.preview.set_playing(False)
            self.statusBar().showMessage("Не удалось запустить воспроизведение превью.", 4000)

    def _pause_playback(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._play_timer.stop()
        self.play_btn.set_playing(False)
        self.preview.set_playing(False)
        player = self._preview_player
        fp = self._current_proxy_fp()
        if player is not None:
            try:
                from PySide6.QtMultimedia import QMediaPlayer

                if (
                    self._proxy_loaded_fp == fp
                    and player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                    and time.monotonic() >= self._player_seek_skip_until
                ):
                    pos = player.position()
                    if pos is not None and pos >= 0:
                        self.current_time = max(0.0, min(self.project.duration, pos / 1000.0))
                player.pause()
            except Exception:  # noqa: BLE001
                pass
        self.current_time = max(0.0, min(self.current_time, self.project.duration))
        self.timeline.canvas.set_playhead(self.current_time)
        self.preview.set_time(self.current_time)
        self._update_transport_labels()
        self._request_still_frame()

    def _finish_playback_at_end(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self.play_btn.set_playing(False)
        self.preview.set_playing(False)
        self.current_time = self.project.duration
        self.timeline.canvas.set_playhead(self.current_time)
        self.preview.set_time(self.current_time)
        self._update_transport_labels()
        player = self._preview_player
        if player is not None:
            try:
                player.pause()
            except Exception:  # noqa: BLE001
                pass
        self.statusBar().showMessage("Воспроизведение завершено", 2500)
        self._request_still_frame()

    def _on_play_tick(self) -> None:
        """Таймер двигает курсор/субтитры по позиции QMediaPlayer; картинку даёт video sink."""
        if not self._playing:
            return
        player = self._preview_player
        if player is None:
            return
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            if player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
                return
            pos = player.position()
        except Exception:  # noqa: BLE001
            return
        if pos is None or pos < 0 or time.monotonic() < self._player_seek_skip_until:
            return
        duration = self.project.duration
        t = max(0.0, min(float(pos) / 1000.0, duration))
        self.current_time = t
        self.timeline.canvas.set_playhead(t, ensure_visible=True)
        self.preview.set_time(t)
        self._update_transport_labels()

    # ---------------- QMediaPlayer, QVideoSink и прокси ----------------
    def _ensure_preview_player(self):
        if self._preview_player is not None:
            return self._preview_player
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink

            output = QAudioOutput(self)
            output.setVolume(0.85)
            sink = QVideoSink(self)
            player = QMediaPlayer(self)
            player.setAudioOutput(output)
            player.setVideoSink(sink)
            player.mediaStatusChanged.connect(self._on_proxy_media_status)
            player.errorOccurred.connect(self._on_preview_player_error)
            sink.videoFrameChanged.connect(self._on_proxy_video_frame)
            self._preview_audio_output = output
            self._proxy_video_sink = sink
            self._preview_player = player
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._preview_player = None
        return self._preview_player

    def _start_proxy_build(self) -> None:
        """Точка входа фоновой сборки прокси; вызывается по таймеру после изменений."""
        if not self.project.video_clips or self.project.duration <= 0.05:
            return
        fp = self._current_proxy_fp()
        if fp == self._proxy_ready_fp and self._proxy_ready_path and Path(self._proxy_ready_path).exists():
            if fp != self._proxy_loaded_fp and self._proxy_loading_fp != fp:
                self._load_proxy_into_player(fp, self._proxy_ready_path)
            return
        if fp == self._proxy_failed_fp:
            return
        if fp == self._proxy_building_fp and self._proxy_worker is not None:
            return
        if self._proxy_worker is not None:
            self._proxy_pending = (fp, self.project.clone())
            if self._proxy_cancel_event is not None:
                self._proxy_cancel_event.set()
            return
        self._begin_proxy_worker(fp, self.project.clone())

    def _begin_proxy_worker(self, fp: str, project_clone: Project) -> None:
        self._proxy_generation += 1
        gen = self._proxy_generation
        try:
            directory = cache_dir() / "preview"
            directory.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            self._proxy_failed_fp = fp
            self._proxy_failed_message = str(exc)
            if self._playing:
                self._playing = False
                self.play_btn.set_playing(False)
                self._play_timer.stop()
                self.preview.set_playing(False)
            self.statusBar().showMessage(f"Не удалось создать папку превью: {exc}", 5000)
            return
        path = directory / f"proxy_{gen:04d}.mp4"
        cancel = threading.Event()
        self._proxy_cancel_event = cancel
        self._proxy_building_fp = fp
        from .. import preview_proxy

        worker = TaskThread(
            lambda: preview_proxy.render_preview_proxy(project_clone, path, cancel_event=cancel),
            pass_progress=False, parent=self, quiet_errors=True,
        )
        self._proxy_worker = worker
        self._track_thread(worker)

        def succeeded(result, g=gen, p=path, f=fp):
            self._on_proxy_worker_success(g, p, f)

        def failed(err, g=gen, p=path, f=fp):
            self._on_proxy_worker_failed(g, p, f, err)

        worker.succeeded.connect(succeeded)
        worker.failed.connect(failed)
        worker.start()

    def _finish_proxy_worker(self, gen: int):
        """Снять текущего воркера и, если нужно, запустить сборку для ожидающего снимка."""
        if gen != self._proxy_generation:
            return None
        self._proxy_worker = None
        self._proxy_cancel_event = None
        self._proxy_building_fp = ""
        pending = self._proxy_pending
        self._proxy_pending = None
        if pending is not None:
            pfp, pclone = pending
            current_fp = self._current_proxy_fp()
            if pfp != current_fp:
                pfp, pclone = current_fp, self.project.clone()
            if pfp == self._proxy_ready_fp and self._proxy_ready_path and Path(self._proxy_ready_path).exists():
                if pfp != self._proxy_loaded_fp and self._proxy_loading_fp != pfp:
                    self._load_proxy_into_player(pfp, self._proxy_ready_path)
            elif pfp != self._proxy_failed_fp and self.project.video_clips:
                self._begin_proxy_worker(pfp, pclone)
            return None
        return self._current_proxy_fp()

    def _on_proxy_worker_success(self, gen: int, path: Path, fp: str) -> None:
        if gen != self._proxy_generation:
            self._unlink_quiet(path)
            return
        pending = self._proxy_pending
        current_fp = self._current_proxy_fp()
        if pending is not None or fp != current_fp:
            self._unlink_quiet(path)
            if pending is None and self.project.video_clips:
                self._proxy_pending = (current_fp, self.project.clone())
            self._finish_proxy_worker(gen)
            return
        self._proxy_worker = None
        self._proxy_cancel_event = None
        self._proxy_building_fp = ""
        if self._proxy_ready_path and self._proxy_ready_path != str(path):
            self._proxy_stale_paths.append(self._proxy_ready_path)
        self._proxy_ready_fp = fp
        self._proxy_ready_path = str(path)
        self._proxy_failed_fp = ""
        self._load_proxy_into_player(fp, str(path))

    def _on_proxy_worker_failed(self, gen: int, path: Path, fp: str, error: str) -> None:
        if gen != self._proxy_generation:
            self._unlink_quiet(path)
            return
        self._unlink_quiet(path)
        if self._proxy_pending is not None:
            self._finish_proxy_worker(gen)
            return
        self._proxy_worker = None
        self._proxy_cancel_event = None
        self._proxy_building_fp = ""
        current_fp = self._current_proxy_fp()
        if fp != current_fp:
            # Проект успел измениться: дождёмся сборки для актуального состояния.
            if self.project.video_clips and current_fp != self._proxy_ready_fp:
                if self._proxy_ready_fp == current_fp and self._proxy_ready_path:
                    self._load_proxy_into_player(current_fp, self._proxy_ready_path)
                else:
                    self._proxy_timer.start()
            return
        self._proxy_failed_fp = fp
        self._proxy_failed_message = str(error or "неизвестная ошибка")
        if self._playing:
            self._playing = False
            self._play_timer.stop()
            self.play_btn.set_playing(False)
            self.preview.set_playing(False)
        self.statusBar().showMessage(
            f"Не удалось подготовить плавное превью: {str(error)[:180]}. Показаны отдельные кадры.",
            7000,
        )
        self._request_still_frame()

    def _load_proxy_into_player(self, fp: str, path: str) -> None:
        player = self._ensure_preview_player()
        if player is None:
            self._proxy_failed_fp = fp
            if self._playing:
                self._playing = False
                self._play_timer.stop()
                self.play_btn.set_playing(False)
                self.preview.set_playing(False)
            return
        self._proxy_loading_fp = fp
        self._proxy_loaded_fp = ""
        try:
            player.stop()
            player.setSource(QUrl.fromLocalFile(path))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._proxy_loading_fp = ""
            self._proxy_failed_fp = fp
            self._proxy_failed_message = str(exc)
            if self._playing:
                self._playing = False
                self._play_timer.stop()
                self.play_btn.set_playing(False)
                self.preview.set_playing(False)
            self.statusBar().showMessage(f"Не удалось открыть превью: {str(exc)[:180]}", 6000)

    def _on_proxy_media_status(self, status) -> None:
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            if status == QMediaPlayer.MediaStatus.EndOfMedia:
                if self._playing:
                    self._finish_playback_at_end()
                return
            if status not in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
                return
            fp = self._proxy_loading_fp
            if not fp or fp != self._proxy_ready_fp:
                return
            self._proxy_loading_fp = ""
            self._proxy_loaded_fp = fp
            self.preview.clear_live_layers()
            if self._playing and self._current_proxy_fp() == fp:
                self._start_proxy_playback()
            elif not self._playing:
                self._request_still_frame()
            self._cleanup_stale_proxy_paths()
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def _on_proxy_video_frame(self, frame) -> None:
        if not self._playing:
            return
        try:
            if self._proxy_loaded_fp != self._current_proxy_fp():
                return
            image = frame.toImage()
            if image is None or image.isNull():
                return
            self.preview.set_frame(image, self.current_time, loading=False)
        except Exception:  # noqa: BLE001
            pass

    def _on_preview_player_error(self, error, error_string: str = "") -> None:
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            if error == QMediaPlayer.Error.NoError:
                return
        except Exception:  # noqa: BLE001
            pass
        fp = self._proxy_loading_fp or self._current_proxy_fp()
        self._proxy_loading_fp = ""
        self._proxy_loaded_fp = ""
        self._proxy_failed_fp = fp
        self._proxy_failed_message = error_string or "ошибка аудиовыхода/видеовыхода"
        if self._playing:
            self._playing = False
            self._play_timer.stop()
            self.play_btn.set_playing(False)
            self.preview.set_playing(False)
        self.statusBar().showMessage(
            f"Превью недоступно: {self._proxy_failed_message[:180]}", 6000,
        )
        self._request_still_frame()

    def _cleanup_stale_proxy_paths(self) -> None:
        keep = {self._proxy_ready_path}
        remaining: list[str] = []
        for path in self._proxy_stale_paths:
            if path in keep:
                continue
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                remaining.append(path)
        self._proxy_stale_paths = remaining

    @staticmethod
    def _unlink_quiet(path: str | Path) -> None:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass

    def _dispose_preview_audio(self) -> None:
        """Остановить проигрыватель превью и освободить файлы прокси."""
        player = self._preview_player
        if player is not None:
            try:
                player.stop()
                player.setSource(QUrl())
            except Exception:  # noqa: BLE001
                pass
        self._preview_player = None
        self._preview_audio_output = None
        self._proxy_video_sink = None
        self._proxy_loaded_fp = ""
        self._proxy_loading_fp = ""
        for path in [self._proxy_ready_path, *self._proxy_stale_paths]:
            if path:
                self._unlink_quiet(path)
        self._proxy_stale_paths.clear()
        self._proxy_ready_path = ""
        self._proxy_ready_fp = ""
        self._proxy_failed_fp = ""
        self._proxy_building_fp = ""

    # ================================================================
    # Undo / снимки
    # ================================================================
    def _push_undo(self, snapshot: str) -> None:
        self.undo_stack.append(snapshot)
        if len(self.undo_stack) > 80:
            self.undo_stack = self.undo_stack[-80:]
        self.redo_stack.clear()

    def _perform(self, label: str, func):
        snapshot = self.project.snapshot()
        try:
            result = func()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            QMessageBox.warning(self, "VertoCut", str(exc) or "Не удалось выполнить действие.")
            return None
        changed = bool(result) if not isinstance(result, (int, float)) else result != 0
        if not changed:
            return result
        self._push_undo(snapshot)
        self.dirty = True
        self._refresh_all()
        if label:
            self.statusBar().showMessage(label, 4000)
        return result

    def _restore_snapshot(self, snapshot: str) -> None:
        path = self.project.path
        self.project = Project.from_dict(json.loads(snapshot))
        self.project.path = path
        self.current_time = max(0.0, min(self.current_time, self.project.duration))
        if self.selected_id and not self.project.find(self.selected_id):
            self.selected_id = ""
        self.timeline.canvas.selected_id = self.selected_id
        self.timeline.canvas.playhead = self.current_time

    def _undo(self) -> None:
        if not self.undo_stack or self._typing_focus():
            return
        self._pause_playback()
        self.redo_stack.append(self.project.snapshot())
        snapshot = self.undo_stack.pop()
        self._restore_snapshot(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage("Действие отменено", 3000)

    def _redo(self) -> None:
        if not self.redo_stack or self._typing_focus():
            return
        self._pause_playback()
        self.undo_stack.append(self.project.snapshot())
        snapshot = self.redo_stack.pop()
        self._restore_snapshot(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage("Действие повторено", 3000)

    def _on_timeline_edit_started(self) -> None:
        self._pause_playback()
        self.preview.clear_live_layers()
        if self._pending_snapshot is None:
            self._pending_snapshot = self.project.snapshot()

    def _on_timeline_model_changed(self) -> None:
        self.current_time = max(0.0, min(self.current_time, self.project.duration))
        self.timeline.canvas.playhead = self.current_time
        self.preview.set_time(self.current_time)
        self._update_durations()
        self._sync_inspector()
        self._update_action_states()
        self._update_window_title()
        self._request_frame_soon()

    def _on_timeline_edit_finished(self) -> None:
        snapshot, self._pending_snapshot = self._pending_snapshot, None
        if snapshot is not None and snapshot != self.project.snapshot():
            self._push_undo(snapshot)
            self.dirty = True
            self.statusBar().showMessage("Фрагмент изменён", 3000)
        self._refresh_all()

    def _on_preview_caption_started(self) -> None:
        self._pause_playback()
        if self._pending_snapshot is None:
            self._pending_snapshot = self.project.snapshot()

    def _on_preview_caption_moved(self, x: float, y: float) -> None:
        self.dirty = True
        self._update_window_title()
        self._sync_inspector()
        self._update_action_states()
        self.statusBar().showMessage(f"Позиция субтитров: {x * 100:.0f}% / {y * 100:.0f}%", 1500)

    def _on_preview_caption_finished(self) -> None:
        snapshot, self._pending_snapshot = self._pending_snapshot, None
        if snapshot is not None and snapshot != self.project.snapshot():
            self._push_undo(snapshot)
            self.dirty = True
        self._refresh_all()

    # ---------- прямое управление видео на превью ----------
    def _on_preview_video_selected(self, clip_id: str) -> None:
        if clip_id and self.project.find(clip_id):
            self._on_timeline_selection(clip_id)

    def _on_preview_video_edit_started(self) -> None:
        self._pause_playback()
        # Сырьевые кадры нужны, чтобы движение/масштаб были видны сразу, а не через
        # время полной пересборки прокси (для длинного ролика это десятки секунд).
        self._request_live_layers(self.current_time)
        if self._pending_snapshot is None:
            self._pending_snapshot = self.project.snapshot()

    def _on_preview_video_transform_changed(self, clip_id: str) -> None:
        found = self.project.find(clip_id)
        if not found or found[0] != "video":
            return
        clip: VideoClip = found[2]
        self.dirty = True
        self._update_window_title()
        self._sync_inspector()
        self._update_action_states()
        self.statusBar().showMessage(
            f"V{clip.track + 1}: размер {clip.scale * 100:.0f} % · центр X {clip.x * 100:.0f} % · "
            f"Y {clip.y * 100:.0f} %. Отпустите мышь, чтобы применить.", 1200,
        )

    def _on_preview_video_edit_finished(self) -> None:
        snapshot, self._pending_snapshot = self._pending_snapshot, None
        changed = snapshot is not None and snapshot != self.project.snapshot()
        if changed:
            self._push_undo(snapshot)
            self.dirty = True
        self._refresh_all()
        if changed:
            self.statusBar().showMessage(
                "Размер и положение видео изменены. Ctrl+Z отменит действие.", 4500,
            )

    # ================================================================
    # Проект: имя, новый, открыть, сохранить, закрыть
    # ================================================================
    def _on_project_name_edited(self) -> None:
        new_name = self.project_name_edit.text().strip() or "Новый проект"
        if new_name == self.project.name:
            self.project_name_edit.setText(new_name)
            return
        if self._playing:
            self._pause_playback()
        snapshot = self.project.snapshot()
        self.project.name = new_name
        self._push_undo(snapshot)
        self.dirty = True
        self._update_window_title()
        self._update_action_states()
        self.statusBar().showMessage("Название проекта изменено", 2500)

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("VertoCut")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("Сохранить изменения в проекте?")
        box.setInformativeText("Если не сохранить, последние изменения будут потеряны.")
        save_btn = box.addButton("Сохранить", QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton("Не сохранять", QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return bool(self._save_project())
        if clicked is discard_btn:
            return True
        return False

    def _new_project(self) -> None:
        if not self._confirm_discard():
            return
        self._pause_playback()
        self.project = Project()
        self.current_time = 0.0
        self.selected_id = ""
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._pending_snapshot = None
        self.dirty = False
        self._video_transcripts.clear()
        self.timeline.canvas.set_project(self.project)
        self.timeline.canvas.offset = 0.0
        self._refresh_all()
        QTimer.singleShot(0, self.timeline.fit_to_width)
        self.statusBar().showMessage("Создан новый проект", 3000)

    def _open_project_dialog(self) -> None:
        if self._typing_focus():
            return
        if not self._confirm_discard():
            return
        start_dir = ""
        if self.project.path:
            start_dir = str(Path(self.project.path).parent)
        elif self.config.get("recent_projects"):
            recent = self.config["recent_projects"]
            if recent:
                start_dir = str(Path(recent[0]).parent)
        if not start_dir:
            start_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation) or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Открыть проект VertCut", start_dir, PROJECT_FILTER)
        if path:
            self._open_project_path(path)

    def _open_project_path(self, path: str) -> None:
        if not self._confirm_discard():
            return
        self._pause_playback()
        try:
            project = load_project(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Открыть проект", str(exc))
            return
        self.project = project
        self.current_time = 0.0
        self.selected_id = ""
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._pending_snapshot = None
        self.dirty = False
        self._video_transcripts.clear()
        self.timeline.canvas.set_project(self.project)
        self.timeline.canvas.offset = 0.0
        self._refresh_all()
        QTimer.singleShot(0, self.timeline.fit_to_width)
        self.remember_recent(path)
        for clip in self.project.audio_clips:
            self._ensure_waveform(clip.path)
        missing = [c for c in [*self.project.video_clips, *self.project.audio_clips] if c.path and not Path(c.path).exists()]
        if missing:
            names = "\n".join(f"• {Path(c.path).name}" for c in missing[:8])
            QMessageBox.warning(
                self, "Исходники не найдены",
                "Некоторые исходные файлы отсутствуют на диске. Их можно найти и вернуть по исходным путям:\n\n" + names,
            )
        self.statusBar().showMessage(f"Проект открыт: {Path(path).name}", 4000)

    def remember_recent(self, path: str) -> None:
        try:
            recent = remember_recent(path)
            self.config["recent_projects"] = recent
        except Exception:  # noqa: BLE001
            pass

    def _save_project(self) -> bool:
        if not self.project.path:
            return self._save_project_as()
        try:
            save_project(self.project, self.project.path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Сохранить проект", f"Не удалось сохранить проект:\n{exc}")
            return False
        self.dirty = False
        self.remember_recent(self.project.path)
        self._update_window_title()
        self._update_action_states()
        self.statusBar().showMessage(f"Проект сохранён: {Path(self.project.path).name}", 3500)
        return True

    def _save_project_as(self) -> bool:
        if self.project.path:
            start_dir = str(Path(self.project.path).parent)
            default_name = Path(self.project.path).name
        else:
            start_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation) or str(Path.home())
            default_name = _safe_filename(self.project.name) + ".vcut"
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить проект VertCut", str(Path(start_dir) / default_name), PROJECT_FILTER)
        if not path:
            return False
        if not path.lower().endswith(".vcut"):
            path += ".vcut"
        try:
            save_project(self.project, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Сохранить проект", f"Не удалось сохранить проект:\n{exc}")
            return False
        self.dirty = False
        self.remember_recent(self.project.path)
        self._update_window_title()
        self._update_action_states()
        self.statusBar().showMessage(f"Проект сохранён: {Path(self.project.path).name}", 3500)
        return True

    def closeEvent(self, event) -> None:
        if not self._allow_close and not self._confirm_discard():
            event.ignore()
            return
        self._stop_background_workers()
        event.accept()

    def _stop_background_workers(self) -> None:
        """Дождаться фоновых потоков, иначе Qt уничтожит работающий QThread с ошибкой."""
        self._pause_playback()
        try:
            self._proxy_timer.stop()
        except Exception:  # noqa: BLE001
            pass
        if self._proxy_cancel_event is not None:
            try:
                self._proxy_cancel_event.set()
            except Exception:  # noqa: BLE001
                pass
        self._proxy_pending = None
        self._pending_snapshot = None
        # Список _background_threads хранит поток до его фактического завершения
        # (сигнал finished), даже если результат уже обработан и убрал его из
        # профильного списка _waveform_workers.
        for worker in list(self._background_threads):
            if worker.isRunning():
                worker.wait(8000)
        self._waveform_workers.clear()
        self._auto_update_worker = None
        self._proxy_worker = None
        self._proxy_cancel_event = None
        try:
            self._frame_loader.pool.waitForDone(5000)
            self._proxy_frame_loader.pool.waitForDone(3000)
        except Exception:  # noqa: BLE001
            pass
        self._dispose_preview_audio()

    def _track_thread(self, worker: TaskThread) -> None:
        """Взять фоновый QThread на учёт до фактического завершения потока."""
        self._background_threads.add(worker)

        def untrack(w=worker):
            self._background_threads.discard(w)
            try:
                w.deleteLater()
            except RuntimeError:
                pass

        worker.finished.connect(untrack)

    # ================================================================
    # Добавление медиа
    # ================================================================
    def _media(self):
        from .. import media

        return media

    def _add_videos_dialog(self) -> None:
        start = self._media_dialog_dir()
        paths, _ = QFileDialog.getOpenFileNames(self, "Добавить видео", start, VIDEO_FILTER)
        if paths:
            self._add_videos(paths)

    def _media_dialog_dir(self) -> str:
        if self.project.video_clips:
            for clip in reversed(self.project.video_clips):
                if Path(clip.path).parent.exists():
                    return str(Path(clip.path).parent)
        return self._default_dialog_dir()

    @staticmethod
    def _default_dialog_dir() -> str:
        """Существующая папка для диалогов: «Видео», затем «Документы», затем домашняя."""
        for location in (
            QStandardPaths.StandardLocation.MoviesLocation,
            QStandardPaths.StandardLocation.DocumentsLocation,
            QStandardPaths.StandardLocation.HomeLocation,
        ):
            candidate = QStandardPaths.writableLocation(location)
            if candidate and Path(candidate).is_dir():
                return candidate
        return str(Path.home())

    def _add_videos(self, paths: list[str]) -> None:
        """Добавить видео. Первый ролик становится основой V1, каждый следующий — сразу поверх на новой дорожке V2+."""
        self._pause_playback()
        media = self._media()
        snapshot = self.project.snapshot()
        added: list[VideoClip] = []
        errors: list[str] = []
        for raw in paths:
            path = str(Path(raw).resolve())
            try:
                if not Path(path).exists():
                    raise FileNotFoundError("файл не найден")
                info = media.probe_media(path)
                if not getattr(info, "has_video", False):
                    errors.append(f"{Path(path).name}: нет видеодорожки")
                    continue
                if info.duration < MIN_CLIP_DURATION:
                    errors.append(f"{Path(path).name}: слишком короткое видео")
                    continue
                aspect = (float(info.width) / float(info.height)) if info.width and info.height else 0.0
                if self.project.base_video_duration < MIN_CLIP_DURATION:
                    # Первое видео — основной полноэкранный видеоряд V1.
                    clip = add_video(
                        self.project, path, info.duration, Path(path).stem,
                        aspect=aspect, start=0.0, scale=1.0, x=0.5, y=0.5,
                    )
                else:
                    # Любое следующее видео сразу ложится поверх, на новую дорожку V2, V3, …
                    base_duration = self.project.base_video_duration
                    track = self.project.next_video_track()
                    clip = add_video(
                        self.project, path, info.duration, Path(path).stem,
                        track=track, start=0.0, scale=0.45, x=0.72, y=0.28,
                        aspect=aspect, mute_source_audio=True,
                    )
                    if clip.duration > base_duration:
                        clip.out_point = clip.in_point + base_duration
                    latest_start = max(0.0, base_duration - clip.duration)
                    clip.start = max(0.0, min(self.current_time, latest_start))
                added.append(clip)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{Path(path).name}: {exc}")
        if added:
            self.project._sync_layout()
            self._push_undo(snapshot)
            self.dirty = True
            self.selected_id = added[-1].id
            self.current_time = self.project.start_of(self.selected_id) or 0.0
            self._refresh_all()
            QTimer.singleShot(0, self.timeline.fit_to_width)
            if any(c.track > 0 for c in added):
                QTimer.singleShot(0, self._reveal_overlay_controls)
            if len(added) == 1 and added[0].track == 0:
                status = "Добавлено видео: 1 (основной видеоряд V1)"
            else:
                tracks = ", ".join(f"V{c.track + 1}" for c in added if c.track > 0)
                status = f"Добавлено видео: {len(added)}; новые видео сразу поверх" + (f" ({tracks})" if tracks else "")
            self.statusBar().showMessage(status + ". Тяните видео на превью или за углы, чтобы менять размер и положение.", 6500)
        if errors:
            QMessageBox.warning(self, "Добавить видео", "Не удалось добавить некоторые файлы:\n\n" + "\n".join(errors[:10]))

    def _add_audio_dialog(self, kind: str) -> None:
        start = self._audio_dialog_dir()
        title = "Добавить музыку" if kind == "music" else "Добавить озвучку"
        paths, _ = QFileDialog.getOpenFileNames(self, title, start, AUDIO_FILTER)
        if paths:
            self._add_audio_files(paths, kind)

    def _audio_dialog_dir(self) -> str:
        if self.project.audio_clips:
            for clip in reversed(self.project.audio_clips):
                if Path(clip.path).parent.exists():
                    return str(Path(clip.path).parent)
        return self._media_dialog_dir()

    def _add_audio_files(self, paths: list[str], kind: str = "music") -> None:
        self._pause_playback()
        media = self._media()
        snapshot = self.project.snapshot()
        added: list[AudioClip] = []
        errors: list[str] = []
        for raw in paths:
            path = str(Path(raw).resolve())
            try:
                if not Path(path).exists():
                    raise FileNotFoundError("файл не найден")
                info = media.probe_media(path)
                if not getattr(info, "has_audio", False):
                    errors.append(f"{Path(path).name}: нет аудиодорожки")
                    continue
                title = Path(path).stem
                # Каждый новый звук — на собственную дорожку (A1, A2, A3…), все звучат параллельно.
                track = self.project.next_audio_track()
                clip = add_audio(
                    self.project, path, info.duration, kind=kind, title=title,
                    track=track, start=0.0,
                )
                added.append(clip)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{Path(path).name}: {exc}")
        if added:
            self._push_undo(snapshot)
            self.dirty = True
            self.selected_id = added[-1].id
            self.current_time = self.project.start_of(self.selected_id) or 0.0
            self._refresh_all()
            for clip in added:
                self._ensure_waveform(clip.path)
            kind_name = "музыки" if kind == "music" else "озвучки"
            self.statusBar().showMessage(
                f"Добавлено {kind_name}: {len(added)} · новые звуковые дорожки — {self.project.audio_track_count}", 4500,
            )
        if errors:
            QMessageBox.warning(self, "Добавить аудио", "Не удалось добавить некоторые файлы:\n\n" + "\n".join(errors[:10]))

    def _ensure_waveform(self, path: str) -> None:
        canvas = self.timeline.canvas
        if path in self._waveforms_requested:
            return
        self._waveforms_requested.add(path)
        worker = TaskThread(lambda: self._media().waveform_peaks(path, 1000), pass_progress=False, parent=self)
        self._waveform_workers.append(worker)
        self._track_thread(worker)

        def done(peaks, p=path, w=worker):
            canvas.set_waveform(p, peaks if peaks else None)
            if w in self._waveform_workers:
                self._waveform_workers.remove(w)

        def failed(err, p=path, w=worker):
            canvas.set_waveform(p, None)
            if w in self._waveform_workers:
                self._waveform_workers.remove(w)

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        worker.start()

    def _record_voice(self) -> None:
        self._pause_playback()
        record_start = max(0.0, min(self.current_time, self.project.duration))
        dialog = RecordDialog(self)
        if dialog.exec() != RecordDialog.DialogCode.Accepted or not dialog.result_path:
            return
        path = dialog.result_path
        try:
            info = self._media().probe_media(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Запись озвучки", f"Запись сохранена, но не удалось её открыть:\n{exc}")
            return
        if info.duration < MIN_CLIP_DURATION:
            QMessageBox.warning(self, "Запись озвучки", "Запись слишком короткая. Попробуйте ещё раз и говорите чуть дольше.")
            return
        snapshot = self.project.snapshot()
        number = sum(1 for c in self.project.audio_clips if c.kind == "voice") + 1
        track = self.project.next_audio_track()
        clip = add_audio(
            self.project, path, info.duration, kind="voice", title=f"Моя озвучка {number}",
            captions_enabled=True, track=track, start=record_start,
        )
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = clip.id
        self.current_time = self.project.start_of(clip.id) or 0.0
        self._refresh_all()
        self._ensure_waveform(path)
        self.statusBar().showMessage(
            f"Озвучка записана на отдельную дорожку A{track + 1}. Теперь можно распознать субтитры.", 6000,
        )

    # ================================================================
    # Операции монтажа
    # ================================================================
    def _selected_clip(self):
        found = self.project.find(self.selected_id) if self.selected_id else None
        return found

    def _delete_selected(self) -> None:
        found = self._selected_clip()
        if not found:
            return
        self._pause_playback()
        track, index, clip = found
        snapshot = self.project.snapshot()
        sibling_id = ""
        lane = sorted(
            (c for c in self.project.track_clips(track) if c.track == clip.track),
            key=lambda c: c.start,
        )
        if len(lane) > 1:
            pos = next((i for i, c in enumerate(lane) if c.id == clip.id), -1)
            if pos > 0:
                sibling_id = lane[pos - 1].id
            elif pos + 1 < len(lane):
                sibling_id = lane[pos + 1].id
        if not delete_clip(self.project, clip.id):
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = sibling_id
        self.current_time = max(0.0, min(self.current_time, self.project.duration))
        self._refresh_all()
        self.statusBar().showMessage("Фрагмент удалён. Ctrl+Z вернёт его обратно.", 4000)

    def _duplicate_selected(self) -> None:
        found = self._selected_clip()
        if not found:
            return
        snapshot = self.project.snapshot()
        new_id = duplicate_clip(self.project, found[2].id)
        if not new_id:
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = new_id
        self.current_time = self.project.start_of(new_id) or self.current_time
        self._refresh_all()
        self.statusBar().showMessage("Фрагмент продублирован", 3500)

    def _split_selected(self) -> None:
        self._pause_playback()
        canvas = self.timeline.canvas
        selected = self.project.find(self.selected_id) if self.selected_id else None
        t = float(self.current_time)
        if selected is not None:
            track, index, clip = selected
            start = self.project.start_of(clip.id) or 0.0
            local = t - start
            if not (MIN_CLIP_DURATION <= local <= clip.duration - MIN_CLIP_DURATION):
                self.statusBar().showMessage("Поставьте курсор внутрь выбранного клипа (не ближе 0,2 с к краю) и нажмите «Разделить».", 5500)
                return
            snapshot = self.project.snapshot()
            new_id = split_clip(self.project, clip.id, t)
            if not new_id:
                return
            self._push_undo(snapshot)
            self.dirty = True
            self.selected_id = new_id
            self._refresh_all()
            self.statusBar().showMessage("Клип разделён на две части", 3500)
            return
        snapshot = self.project.snapshot()
        created = split_at(self.project, t)
        if not created:
            self.statusBar().showMessage("Поставьте курсор внутрь клипа и нажмите «Разделить».", 4500)
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = created[0]
        self._refresh_all()
        self.statusBar().showMessage("Клипы под курсором разделены", 3500)

    def _join_selected(self) -> None:
        found = self._selected_clip()
        if not found:
            self.statusBar().showMessage("Выберите клип, который нужно склеить с предыдущим.", 3500)
            return
        track, index, clip = found
        if not can_join_with_previous(self.project, clip.id):
            QMessageBox.information(
                self, "Склеить с предыдущим",
                "Склеить можно только соседние непрерывные части одного и того же исходника "
                "(например, после разделения или обрезки).\n\n"
                "Видео на одной дорожке можно перетаскивать мышью по таймлайну и переносить на другую видеодорожку. "
                "Чтобы добавить ещё одно видео поверх, нажмите «+ Видео».",
            )
            return
        lane = sorted(
            (c for c in self.project.track_clips(track) if c.track == clip.track),
            key=lambda c: c.start,
        )
        pos = next((i for i, c in enumerate(lane) if c.id == clip.id), -1)
        prev_id = lane[pos - 1].id if pos > 0 else ""
        snapshot = self.project.snapshot()
        if not join_with_previous(self.project, clip.id):
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = prev_id
        self._refresh_all()
        self.statusBar().showMessage("Фрагменты склеены в один", 3500)

    def _reorder_selected(self, direction: int) -> None:
        found = self._selected_clip()
        if not found:
            return
        snapshot = self.project.snapshot()
        if not reorder_clip(self.project, found[2].id, direction):
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.current_time = self.project.start_of(self.selected_id) or 0.0
        self._refresh_all()
        self.statusBar().showMessage("Порядок фрагментов изменён", 3000)

    def _apply_trim(self, track: str) -> None:
        found = self._selected_clip()
        if not found or found[0] != track:
            return
        clip = found[2]
        if track == "video":
            in_spin, out_spin = self.video_in_spin, self.video_out_spin
        else:
            in_spin, out_spin = self.audio_in_spin, self.audio_out_spin
        new_in, new_out = float(in_spin.value()), float(out_spin.value())
        if new_out - new_in < MIN_CLIP_DURATION:
            QMessageBox.warning(self, "Обрезка", f"Минимальная длина фрагмента — {MIN_CLIP_DURATION:.1f} с.")
            return
        snapshot = self.project.snapshot()
        try:
            trim_clip(self.project, clip.id, in_point=new_in, out_point=new_out)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Обрезка", str(exc))
            return
        self._pause_playback()
        self._push_undo(snapshot)
        self.dirty = True
        self.current_time = max(0.0, min(self.current_time, self.project.duration))
        self._refresh_all()
        self.statusBar().showMessage("Границы фрагмента применены", 3500)

    def _apply_video_layer(self) -> None:
        """Применить начало, размер и положение к любому видео (V1 и V2+)."""
        found = self._selected_clip()
        if not found or found[0] != "video":
            return
        clip: VideoClip = found[2]
        new_start = max(0.0, float(self.video_layer_start_spin.value()))
        scale = float(self.video_scale_spin.value()) / 100.0
        x = float(self.video_pos_x_spin.value()) / 100.0
        y = float(self.video_pos_y_spin.value()) / 100.0
        if (
            abs(new_start - clip.start) < 0.005
            and abs(scale - clip.scale) < 0.0005
            and abs(x - clip.x) < 0.0005
            and abs(y - clip.y) < 0.0005
        ):
            self.statusBar().showMessage("Размер и положение видео не изменились", 2500)
            return
        snapshot = self.project.snapshot()
        self._pause_playback()
        start_changed = abs(new_start - clip.start) >= 0.005
        clip.start = new_start
        clip.scale = min(2.0, max(0.1, scale))
        clip.x = min(1.0, max(0.0, x))
        clip.y = min(1.0, max(0.0, y))
        self.project._sync_layout()
        self._push_undo(snapshot)
        self.dirty = True
        self.current_time = (
            clip.start if start_changed else max(0.0, min(self.current_time, self.project.duration))
        )
        self._refresh_all()
        self.statusBar().showMessage(
            f"Видео V{clip.track + 1}: начало {clip.start:.2f} с, размер {clip.scale * 100:.0f} %, "
            f"центр ({clip.x * 100:.0f} %, {clip.y * 100:.0f} %). Ctrl+Z отменит.", 5000,
        )

    def _apply_audio_start(self) -> None:
        """Сдвинуть выбранный аудиофрагмент по времени; его дорожка остаётся отдельной."""
        found = self._selected_clip()
        if not found or found[0] != "audio":
            return
        clip: AudioClip = found[2]
        new_start = max(0.0, float(self.audio_start_spin.value()))
        if abs(new_start - clip.start) < 0.005:
            self.statusBar().showMessage("Начало аудиофрагмента не изменилось", 2500)
            return
        snapshot = self.project.snapshot()
        self._pause_playback()
        clip.start = new_start
        self.project._sync_layout()
        self._push_undo(snapshot)
        self.dirty = True
        self.current_time = max(0.0, min(clip.start, self.project.duration))
        self._refresh_all()
        self.statusBar().showMessage(
            f"Аудиофрагмент начинается с {clip.start:.2f} с на дорожке A{clip.track + 1}", 4500,
        )

    def _on_audio_cc_toggled(self, checked: bool) -> None:
        if self._syncing_inspector:
            return
        found = self._selected_clip()
        if not found or found[0] != "audio":
            return
        clip = found[2]
        if bool(clip.captions_enabled) == bool(checked):
            return
        snapshot = self.project.snapshot()
        clip.captions_enabled = bool(checked)
        self._push_undo(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage("Субтитры фрагмента " + ("включены" if checked else "выключены"), 3000)

    # ================================================================
    # Звук исходного видео и извлечение звуковой дорожки
    # ================================================================
    def _on_video_source_audio_toggled(self, checked: bool) -> None:
        if self._syncing_inspector:
            return
        found = self._selected_clip()
        if not found or found[0] != "video":
            return
        clip: VideoClip = found[2]
        new_mute = not bool(checked)
        if bool(clip.mute_source_audio) == new_mute:
            return
        snapshot = self.project.snapshot()
        clip.mute_source_audio = new_mute
        self._push_undo(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage(
            "Звук исходного видео " + ("включён" if checked else "отключён"), 3500,
        )

    def _extract_audio_from_selected(self) -> None:
        found = self._selected_clip()
        if not found or found[0] != "video":
            QMessageBox.information(
                self, "Извлечь звук",
                "Выберите видеоклип на таймлайне — звук извлекается из выбранного видеофрагмента.",
            )
            return
        clip: VideoClip = found[2]
        self._pause_playback()
        media = self._media()
        if not clip.path or not Path(clip.path).exists():
            QMessageBox.warning(self, "Извлечь звук", f"Не найден исходный видеофайл:\n{clip.path}")
            return
        try:
            info = media.probe_media(clip.path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Извлечь звук", f"Не удалось прочитать видеофайл:\n{exc}")
            return
        if not info.has_audio:
            QMessageBox.information(
                self, "Извлечь звук",
                f"В файле «{Path(clip.path).name}» нет звуковой дорожки — извлекать нечего.",
            )
            return
        video_start = self.project.start_of(clip.id) or 0.0
        audio_duration = self.project.audio_duration
        dialog = ExtractAudioDialog(clip.title or Path(clip.path).stem, video_start, audio_duration, self)
        if dialog.exec() != ExtractAudioDialog.DialogCode.Accepted or not dialog.result_data:
            return
        mode = str(dialog.result_data.get("mode") or "add")
        mute = bool(dialog.result_data.get("mute", False))

        if mode == "save":
            base = Path(clip.path).parent
            if not base.is_dir():
                base = Path(self._default_dialog_dir())
            default = str(base / (_safe_filename(Path(clip.path).stem + " — звук") + ".wav"))
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить звук в WAV", default, "WAV аудио (*.wav)")
            if not path:
                return
            if not path.lower().endswith(".wav"):
                path += ".wav"
            target_wav = Path(path)

            def save_job(progress):
                progress("Извлекаем звук из видео…")
                return media.extract_audio_track(clip.path, target_wav, start=clip.in_point, end=clip.out_point)

            status, result = self._execute_task("Извлечение звука", "Извлекаем звук из видео…", save_job)
            if status == "error":
                QMessageBox.warning(self, "Извлечь звук", f"Не удалось извлечь звук:\n{result}")
                return
            if status == "ok":
                self.statusBar().showMessage(f"Звук сохранён: {result}", 7000)
                QMessageBox.information(self, "Звук сохранён", f"Звуковая дорожка сохранена:\n{result}")
            return

        snapshot = self.project.snapshot()
        try:
            directory = cache_dir() / "extracted"
            directory.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Извлечь звук", f"Не удалось создать папку для извлечённого звука:\n{exc}")
            return
        token = uuid.uuid4().hex[:8]
        wav_path = directory / f"{_safe_filename(Path(clip.path).stem)}_audio_{token}.wav"

        def job(progress):
            progress("Извлекаем звуковую дорожку из видео…")
            result_path = media.extract_audio_track(
                clip.path, wav_path, start=clip.in_point, end=clip.out_point,
            )
            wav_info = media.probe_media(result_path)
            return {
                "path": str(result_path),
                "duration": float(wav_info.duration or clip.duration),
            }

        status, result = self._execute_task("Извлечение звука", "Извлекаем звуковую дорожку из видео…", job)
        if status == "error":
            QMessageBox.warning(self, "Извлечь звук", f"Не удалось извлечь звук:\n{result}")
            return
        if status != "ok" or not isinstance(result, dict):
            return
        current = self.project.find(clip.id)
        if not current or current[0] != "video":
            QMessageBox.warning(self, "Извлечь звук", "Видеоклип был изменён или удалён во время извлечения.")
            return
        actual_clip: VideoClip = current[2]
        try:
            if mute:
                actual_clip.mute_source_audio = True
            # Новая отдельная дорожка: звук синхронен видео и не конфликтует с музыкой/записью.
            track = self.project.next_audio_track()
            title = f"{actual_clip.title or Path(actual_clip.path).stem} — звук"
            extracted = add_audio(
                self.project, str(result["path"]), float(result["duration"]),
                kind="voice", title=title, captions_enabled=True,
                track=track, start=float(actual_clip.start),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Извлечь звук", f"Не удалось добавить звук в проект:\n{exc}")
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = extracted.id
        self.current_time = self.project.start_of(extracted.id) or self.current_time
        self._refresh_all()
        self._ensure_waveform(extracted.path)
        message = (
            f"Звук извлечён: {float(result['duration']):.1f} с · новая дорожка A{extracted.track + 1} · "
            f"начало {fmt_time(extracted.start)}"
        )
        if mute:
            message += " · звук исходника отключён"
        self.statusBar().showMessage(message + ". Ctrl+Z отменит действие.", 8000)

    # ================================================================
    # Субтитры
    # ================================================================
    def _on_global_cc_toggled(self, checked: bool) -> None:
        if self._syncing_inspector:
            return
        if bool(self.project.subtitles_enabled) == bool(checked):
            return
        snapshot = self.project.snapshot()
        self.project.subtitles_enabled = bool(checked)
        self._push_undo(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage("Показ субтитров " + ("включён" if checked else "выключен"), 3000)

    def _reset_subtitle_position(self) -> None:
        style = self.project.subtitle_style
        if abs(style.position_x - 0.5) < 1e-4 and abs(style.position_y - 0.74) < 1e-4:
            return
        snapshot = self.project.snapshot()
        style.position_x = 0.5
        style.position_y = 0.74
        self._push_undo(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage("Позиция субтитров сброшена", 3000)

    def _edit_subtitle_style(self) -> None:
        self._pause_playback()
        dialog = SubtitleStyleDialog(self.project.subtitle_style, self)
        if dialog.exec() != SubtitleStyleDialog.DialogCode.Accepted:
            return
        snapshot = self.project.snapshot()
        self.project.subtitle_style = dialog.result_style()
        self._push_undo(snapshot)
        self.dirty = True
        self._refresh_all()
        self.statusBar().showMessage("Стиль субтитров обновлён", 3000)

    def _recognize_from_sidebar(self) -> None:
        found = self._selected_clip()
        target_id = ""
        if found and found[0] == "audio":
            target_id = found[2].id
        else:
            for clip in self.project.audio_clips:
                if clip.is_voice and clip.caption_count() == 0:
                    target_id = clip.id
                    break
            if not target_id and self.project.audio_clips:
                target_id = self.project.audio_clips[0].id
        if not target_id:
            QMessageBox.information(self, "Автосубтитры", "Сначала добавьте или запишите озвучку на аудиодорожку. Затем нажмите «Распознать озвучку».")
            return
        self.selected_id = target_id
        self.timeline.canvas.set_selection(target_id)
        self._sync_inspector()
        self._update_action_states()
        self._recognize_selected()

    def _recognize_selected(self) -> None:
        found = self._selected_clip()
        if not found or found[0] != "audio":
            QMessageBox.information(self, "АвтоСубтитры", "Выберите фрагмент озвучки на аудиодорожке — субтитры распознаются из него.")
            return
        clip = found[2]
        self._pause_playback()
        snapshot = self.project.snapshot()
        clip_copy = copy.deepcopy(clip)
        language = str(self.config.get("whisper_language") or "") or None

        def job(progress):
            from .. import subtitles

            progress("Распознаём речь. Это может занять несколько секунд…")
            return subtitles.transcribe_clip(clip_copy, language=language)

        status, result = self._execute_task("Автосубтитры", "Готовим распознавание речи…", job)
        if status == "cancelled":
            self.statusBar().showMessage("Распознавание отменено", 3000)
            return
        if status == "error":
            QMessageBox.warning(self, "Автосубтитры", f"Не удалось распознать речь:\n{result}")
            return
        captions = list(result or [])
        current_found = self.project.find(clip_copy.id)
        if not current_found or current_found[0] != "audio":
            QMessageBox.information(self, "Автосубтитры", "Фрагмент аудио был изменён или удалён во время распознавания.")
            return
        actual_clip: AudioClip = current_found[2]
        if not captions:
            QMessageBox.information(
                self, "Автосубтитры",
                "Речь в этом фрагменте не распознана. Проверьте, что выбрана озвучка (а не музыка), "
                "громкость достаточная, а язык речи поддерживается. Можно выбрать язык вручную в «Настройках».",
            )
            return
        set_captions(self.project, actual_clip.id, captions)
        actual_clip.captions_enabled = True
        self._push_undo(snapshot)
        self.dirty = True
        self.current_time = self.project.start_of(actual_clip.id) or 0.0
        self._refresh_all()
        self._seek_to(self.current_time + 0.2)
        count = actual_clip.caption_count()
        self.statusBar().showMessage(f"Субтитры готовы: {count} фраз. Их можно перетаскивать в превью.", 6000)

    # ================================================================
    # Фоновые задачи
    # ================================================================
    def _execute_task(self, title: str, initial_text: str, func, cancel_event=None, cancelable: bool = False, pass_progress: bool = True):
        dialog = TaskDialog(self, title, initial_text, cancelable=cancelable)
        if cancel_event is not None:
            dialog.set_cancel_event(cancel_event)
        worker = TaskThread(func, pass_progress=pass_progress, parent=self)
        state = {"ok": False}

        def on_success(value):
            state["ok"] = True
            dialog.mark_success()

        def on_failed(err):
            state["ok"] = False
            dialog.mark_error()

        worker.progress.connect(dialog.handle_progress)
        worker.succeeded.connect(on_success)
        worker.failed.connect(on_failed)
        worker.start()
        dialog.exec()
        worker.wait(20000)
        if worker.isRunning():
            worker.wait(30000)
        if dialog.cancelled:
            result = ("cancelled", None)
        elif state["ok"]:
            result = ("ok", worker.result)
        else:
            result = ("error", worker.error or "Неизвестная ошибка")
        worker.deleteLater()
        return result

    # ================================================================
    # ИИ-нарезка
    # ================================================================
    def _ai_cut_dialog(self) -> None:
        if not self.project.video_clips:
            QMessageBox.information(self, "ИИ-нарезка", "Сначала добавьте видео на таймлайн.")
            return
        self._pause_playback()
        selected_video = self.selected_id if (self.selected_id and (self.project.find(self.selected_id) or ("",))[0] == "video") else ""
        dialog = AICutDialog(self.project, selected_video, str(self.config.get("api_key") or ""), self)
        if dialog.exec() != AICutDialog.DialogCode.Accepted or not dialog.result_data:
            return
        options = dialog.result_data
        found = self.project.find(options["clip_id"])
        if not found or found[0] != "video":
            QMessageBox.warning(self, "ИИ-нарезка", "Выбранный видеоклип не найден.")
            return
        clip: VideoClip = found[2]
        snapshot = self.project.snapshot()
        engine = options["engine"]
        target = float(options["target_duration"])
        count = int(options["max_clips"])
        placement = options["placement"]
        try:
            from ..ai import AICutError, DeepSeekClient, build_transcript_for_ai, choose_moments, even_cuts
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "ИИ-нарезка", f"Не удалось загрузить модуль ИИ: {exc}")
            return

        if engine == "ai":
            key = str(options.get("api_key") or "").strip()
            if options.get("remember_key"):
                try:
                    update_config(api_key=key)
                    self.config["api_key"] = key
                except Exception:  # noqa: BLE001
                    pass
            clip_snapshot = copy.deepcopy(clip)
            cache_key = (clip_snapshot.path, round(clip_snapshot.in_point, 2), round(clip_snapshot.out_point, 2))
            cached = self._video_transcripts.get(cache_key)
            language = str(self.config.get("whisper_language") or "") or None
            base_url = str(self.config.get("api_base") or "https://api.deepseek.com")
            model = str(self.config.get("api_model") or "deepseek-chat")

            def job(progress):
                from .. import subtitles

                progress("Распознаём речь в выбранном видео…")
                captions = cached if cached is not None else subtitles.transcribe_clip(clip_snapshot, language=language)
                segments = build_transcript_for_ai(captions, clip_snapshot.in_point, clip_snapshot.out_point)
                if not segments:
                    raise AICutError(
                        "В выбранном фрагменте не распознана речь — ИИ не может выбрать смысловые моменты. "
                        "Попробуйте локальную нарезку на равные части или выберите клип с озвученной речью."
                    )
                progress("DeepSeek выбирает лучшие моменты…")
                client = DeepSeekClient(api_key=key, base_url=base_url, model=model, timeout=90)
                plan = choose_moments(segments, clip_snapshot.in_point, clip_snapshot.out_point, target_duration=target, max_clips=count, client=client)
                return {"captions": captions, "plan": plan}

            status, result = self._execute_task("ИИ-нарезка", "Готовим расшифровку речи…", job)
            if status == "cancelled":
                return
            if status == "error":
                QMessageBox.warning(self, "ИИ-нарезка", str(result))
                return
            self._video_transcripts[cache_key] = result["captions"]
            plan = result["plan"]
        else:
            plan = even_cuts(clip.in_point, clip.out_point, target, count)

        if not plan:
            QMessageBox.warning(self, "ИИ-нарезка", "Не удалось подобрать моменты. Проверьте длину клипа и параметры нарезки.")
            return
        confirm = AIConfirmDialog(clip, plan, placement, engine, self)
        if confirm.exec() != AIConfirmDialog.DialogCode.Accepted:
            return
        current = self.project.find(clip.id)
        if not current or current[0] != "video":
            QMessageBox.warning(self, "ИИ-нарезка", "Клип изменился во время подбора. Повторите попытку.")
            return
        try:
            ids = apply_ai_cuts(self.project, clip.id, plan, mode=placement)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "ИИ-нарезка", str(exc))
            return
        self._push_undo(snapshot)
        self.dirty = True
        self.selected_id = ids[0] if ids else ""
        self.current_time = self.project.start_of(self.selected_id) or 0.0
        self._refresh_all()
        method = "ИИ DeepSeek" if engine == "ai" else "равные интервалы"
        self.statusBar().showMessage(f"Нарезка готова ({method}): {len(ids)} фрагм. · Ctrl+Z отменит.", 6000)

    # ================================================================
    # Экспорт
    # ================================================================
    def _export_dialog(self) -> None:
        if self._typing_focus():
            return
        if not self.project.video_clips:
            QMessageBox.information(self, "Экспорт", "В проекте нет видео. Добавьте хотя бы один видеоклип и повторите экспорт.")
            return
        self._pause_playback()
        base = ""
        if self.project.path:
            base = str(Path(self.project.path).parent)
        if not base or not Path(base).exists():
            base = self._default_dialog_dir()
        default = str(Path(base) / (_safe_filename(self.project.name) + ".mp4"))
        path, _ = QFileDialog.getSaveFileName(self, "Экспортировать видео", default, EXPORT_FILTER)
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        self._export_to_file(path)

    def _export_to_file(self, output: str, announce: bool = True) -> bool:
        if not self.project.video_clips:
            if announce:
                QMessageBox.information(self, "Экспорт", "В проекте нет видео.")
            return False
        self._pause_playback()
        missing = [c for c in [*self.project.video_clips, *self.project.audio_clips] if c.path and not Path(c.path).exists()]
        if missing:
            names = "\n".join(f"• {c.path}" for c in missing[:8])
            QMessageBox.warning(self, "Экспорт", "Не найдены исходные файлы:\n\n" + names)
            return False
        target = Path(output)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "Экспорт", f"Не удалось создать папку для экспорта:\n{exc}")
            return False
        snapshot = self.project.clone()
        cancel_event = threading.Event()

        def job(progress):
            from .. import media

            progress("Готовим экспорт видео…")
            return media.export_project(
                snapshot, target,
                progress=lambda fraction: progress(float(fraction)),
                cancel_event=cancel_event,
            )

        status, result = self._execute_task("Экспорт видео", "Собираем вертикальное видео 9:16…", job, cancel_event=cancel_event, cancelable=True)
        if status == "cancelled":
            self.statusBar().showMessage("Экспорт отменён", 4000)
            return False
        if status == "error":
            QMessageBox.critical(self, "Экспорт", f"Не удалось экспортировать видео:\n{result}")
            return False
        self._last_export_path = str(result or target)
        self.statusBar().showMessage(f"Готово! Видео сохранено: {self._last_export_path}", 8000)
        if announce:
            box = QMessageBox(self)
            box.setWindowTitle("Экспорт завершён")
            box.setIcon(QMessageBox.Icon.Information)
            box.setText("Видео готово!")
            box.setInformativeText(f"Файл сохранён:\n{self._last_export_path}\n\nМожно загружать в TikTok или YouTube Shorts.")
            open_btn = box.addButton("Открыть папку", QMessageBox.ButtonRole.ActionRole)
            box.addButton("Готово", QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            if box.clickedButton() is open_btn:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._last_export_path).parent)))
        return True

    # ================================================================
    # Настройки и обновления
    # ================================================================
    def _open_settings(self) -> None:
        self._pause_playback()
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() != SettingsDialog.DialogCode.Accepted:
            return
        values = dialog.result_values()
        self.config.update(values)
        try:
            save_config(self.config)
            self.statusBar().showMessage("Настройки сохранены", 3000)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Настройки", f"Не удалось сохранить настройки:\n{exc}")

    def _manual_check_updates(self) -> None:
        self._pause_playback()
        try:
            from .. import updater
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Обновления", f"Модуль обновлений недоступен:\n{exc}")
            return
        status, result = self._execute_task(
            "Проверка обновлений", "Спрашиваем GitHub Releases…",
            lambda: updater.check_for_update(), pass_progress=False,
        )
        if status == "error":
            QMessageBox.warning(self, "Обновления", f"Не удалось проверить обновления:\n{result}")
            return
        info = result or {}
        self._store_update_check_time()
        if info.get("update_available"):
            self._prompt_update(info)
        else:
            QMessageBox.information(
                self, "Обновления",
                f"У вас установлена последняя версия VertCut {info.get('current', APP_VERSION)}.\n\n"
                f"Репозиторий: {RELEASES_PAGE}",
            )

    def _store_update_check_time(self) -> None:
        try:
            self.config["last_update_check"] = time.time()
            save_config(self.config)
        except Exception:  # noqa: BLE001
            pass

    def _auto_check_updates(self) -> None:
        if self._auto_update_running:
            return
        try:
            last = float(self.config.get("last_update_check") or 0)
        except (TypeError, ValueError):
            last = 0.0
        if time.time() - last < 6 * 3600:
            return
        try:
            from .. import updater
        except Exception:  # noqa: BLE001
            return
        self._auto_update_running = True
        worker = TaskThread(lambda: updater.check_for_update(), pass_progress=False, parent=self)

        def done(info):
            self._auto_update_running = False
            self._auto_update_worker = None
            self._store_update_check_time()
            if isinstance(info, dict) and info.get("update_available"):
                self._prompt_update(info)

        def failed(_err):
            self._auto_update_running = False
            self._auto_update_worker = None

        worker.succeeded.connect(done)
        worker.failed.connect(failed)
        self._auto_update_worker = worker
        self._track_thread(worker)
        worker.start()

    def _prompt_update(self, info: dict) -> None:
        dialog = UpdateDialog(info, self)
        if dialog.exec() != UpdateDialog.DialogCode.Accepted:
            return
        self._download_and_install_update(info)

    def _download_and_install_update(self, info: dict) -> None:
        try:
            from .. import updater
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Обновление", str(exc))
            return

        def job(progress):
            progress("Скачиваем установщик новой версии…")
            return updater.download_update(info, progress=lambda done, total: progress((done, total)))

        status, result = self._execute_task("Обновление VertCut", "Скачиваем установщик новой версии…", job, cancelable=False)
        if status == "error":
            QMessageBox.warning(self, "Обновление", f"Не удалось скачать обновление:\n{result}")
            return
        if status != "ok" or not result:
            return
        path = result.get("path") if isinstance(result, dict) else str(result)
        if not path or not Path(path).exists():
            QMessageBox.warning(self, "Обновление", "Установщик обновления не найден после загрузки.")
            return
        QMessageBox.information(
            self, "Обновление готово",
            "Установщик загружен. Сейчас VertCut закроется, обновит файлы и запустится снова.\n\n"
            "Проекты и настройки сохранятся.",
        )
        try:
            updater.install_update(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Обновление", f"Не удалось запустить установщик:\n{exc}")
            return
        self._allow_close = True
        self.dirty = False
        QApplication.quit()

    # ================================================================
    # Drag & Drop
    # ================================================================
    def dragEnterEvent(self, event) -> None:
        if self._urls_acceptable(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if self._urls_acceptable(event):
            event.acceptProposedAction()

    def _urls_acceptable(self, event) -> bool:
        mime = event.mimeData()
        if not mime.hasUrls():
            return False
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            p = url.toLocalFile()
            if is_video_path(p) or is_audio_path(p) or p.lower().endswith(".vcut"):
                return True
        return False

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if not mime.hasUrls():
            event.ignore()
            return
        videos: list[str] = []
        audios: list[str] = []
        projects: list[str] = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            p = url.toLocalFile()
            if p.lower().endswith(".vcut"):
                projects.append(p)
            elif is_video_path(p):
                videos.append(p)
            elif is_audio_path(p):
                audios.append(p)
        event.acceptProposedAction()
        if projects:
            self._open_project_path(projects[0])
            return
        if videos:
            self._add_videos(videos)
        if audios:
            self._add_audio_files(audios, kind="music")
