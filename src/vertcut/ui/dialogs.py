"""Диалоги VertCut: ИИ-нарезка, стиль субтитров, настройки, запись, обновления."""
from __future__ import annotations

import copy
import shutil
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import DEFAULTS
from ..paths import cache_dir
from ..project import Project, SubtitleStyle, fmt_time, fmt_clock
from ..theme import ACCENT, BORDER, DANGER, MUTED, PANEL, PANEL_ALT, TEXT, rgba
from ..version import APP_VERSION


def _button(text: str, name: str = "") -> QPushButton:
    btn = QPushButton(text)
    if name:
        btn.setObjectName(name)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def _title(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("dialogTitle")
    return label


def _subtitle(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("dialogSubtitle")
    label.setWordWrap(True)
    return label


def _field_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color:{MUTED}; font-size:11px; font-weight:700;")
    return label


def _hline() -> QFrame:
    line = QFrame()
    line.setObjectName("separator")
    line.setFrameShape(QFrame.Shape.HLine)
    return line


class TaskDialog(QDialog):
    """Модальный прогресс для фоновой задачи. Не закрывается крестиком во время работы."""

    def __init__(self, parent, title: str, text: str, cancelable: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(500)
        self.cancelable = cancelable
        self.cancelled = False
        self.cancel_event = None
        self._closed_by_task = False
        self._base_text = text
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 22)
        layout.setSpacing(13)
        layout.addWidget(_title(title))
        self.status_label = QLabel(text)
        self.status_label.setObjectName("dialogSubtitle")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(9)
        self.bar.setRange(0, 0)  # бесконечный, пока не пришёл числовой прогресс
        layout.addWidget(self.bar)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.cancel_button = _button("Отмена", "ghost")
        self.cancel_button.setVisible(cancelable)
        self.cancel_button.clicked.connect(self._request_cancel)
        bottom.addWidget(self.cancel_button)
        layout.addLayout(bottom)
        if not cancelable:
            flags = self.windowFlags()
            self.setWindowFlags(flags & ~Qt.WindowType.WindowCloseButtonHint)

    def set_cancel_event(self, event) -> None:
        self.cancel_event = event

    def _request_cancel(self) -> None:
        if self.cancelled or not self.cancelable:
            return
        self.cancelled = True
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Останавливаем…")
        self.status_label.setText("Аккуратно останавливаем задачу…")

    def handle_progress(self, value) -> None:
        if isinstance(value, str):
            self._base_text = value
            self.status_label.setText(value)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            done, total = value
            try:
                done_f, total_f = float(done), float(total)
            except (TypeError, ValueError):
                return
            if total_f > 0:
                pct = max(0, min(100, int(done_f * 100 / total_f)))
                self.bar.setRange(0, 100)
                self.bar.setValue(pct)
                self.status_label.setText(f"{self._base_text}  ·  {pct}%")
        elif isinstance(value, dict):
            if value.get("text"):
                self._base_text = str(value["text"])
                self.status_label.setText(self._base_text)
            if value.get("cancelled"):
                self._closed_by_task = True
                self.reject()
        elif isinstance(value, (int, float)):
            fraction = max(0.0, min(1.0, float(value)))
            pct = int(round(fraction * 100))
            self.bar.setRange(0, 100)
            self.bar.setValue(pct)
            self.status_label.setText(f"{self._base_text}  ·  {pct}%")

    def mark_success(self) -> None:
        self._closed_by_task = True
        if self.bar.maximum() == 0:
            self.bar.setRange(0, 100)
            self.bar.setValue(100)
        self.accept()

    def mark_error(self) -> None:
        self._closed_by_task = True
        self.reject()

    def reject(self) -> None:
        if not self._closed_by_task and self.isVisible():
            if self.cancelable and not self.cancelled:
                self._request_cancel()
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if not self._closed_by_task:
            if self.cancelable and not self.cancelled:
                self._request_cancel()
            event.ignore()
            return
        event.accept()


class AICutDialog(QDialog):
    """Параметры ИИ-нарезки: длительность, число клипов, ключ DeepSeek, режим."""

    def __init__(self, project: Project, selected_id: str, api_key: str = "", parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("ИИ-нарезка")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.result_data: dict | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)
        layout.addWidget(_title("ИИ-нарезка"))
        layout.addWidget(_subtitle(
            "DeepSeek получит расшифровку речи с таймкодами и выберет лучшие моменты примерно на заданную длительность. "
            "Видео остаётся на компьютере — в API уходит только текст расшифровки."
        ))

        form = QGridLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        form.setColumnStretch(1, 1)

        form.addWidget(_field_label("ЧТО НАРЕЗАТЬ"), 0, 0)
        self.source_combo = QComboBox()
        for i, clip in enumerate(project.video_clips):
            self.source_combo.addItem(f"{i + 1:02d} · {clip.title}  —  {clip.duration:.1f} с", clip.id)
        if selected_id:
            idx = self.source_combo.findData(selected_id)
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
        form.addWidget(self.source_combo, 0, 1, 1, 3)

        form.addWidget(_field_label("ДЛИНА МОМЕНТА"), 1, 0)
        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(3.0, 300.0)
        self.target_spin.setDecimals(1)
        self.target_spin.setSingleStep(5.0)
        self.target_spin.setValue(30.0)
        self.target_spin.setSuffix(" с")
        form.addWidget(self.target_spin, 1, 1)
        form.addWidget(_field_label("СКОЛЬКО МОМЕНТОВ"), 1, 2)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 8)
        self.count_spin.setValue(3)
        self.count_spin.setSuffix(" шт.")
        form.addWidget(self.count_spin, 1, 3)

        form.addWidget(_field_label("ЧТО СДЕЛАТЬ"), 2, 0)
        self.replace_radio = QRadioButton("Оставить только выбранные моменты")
        self.after_radio = QRadioButton("Добавить моменты после выбранного клипа")
        self.replace_radio.setChecked(True)
        form.addWidget(self.replace_radio, 2, 1, 1, 3)
        form.addWidget(self.after_radio, 3, 1, 1, 3)

        form.addWidget(_field_label("КЛЮЧ DEEPSEEK"), 4, 0)
        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self.key_edit = QLineEdit(api_key)
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("sk-… — ключ из platform.deepseek.com")
        key_row.addWidget(self.key_edit, 1)
        self.show_key = QCheckBox("Показать")
        self.show_key.toggled.connect(lambda on: self.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        key_row.addWidget(self.show_key)
        form.addLayout(key_row, 4, 1, 1, 3)
        self.remember_key = QCheckBox("Запомнить ключ на этом компьютере (локально, в профиле пользователя)")
        self.remember_key.setChecked(True)
        form.addWidget(self.remember_key, 5, 1, 1, 3)
        link = QLabel('<a href="https://platform.deepseek.com/api_keys" style="color:#FFE04A; text-decoration:none;">Получить API-ключ на platform.deepseek.com →</a>')
        link.setOpenExternalLinks(True)
        link.setStyleSheet("font-size:11px;")
        form.addWidget(link, 6, 1, 1, 3)
        layout.addLayout(form)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color:{DANGER}; font-size:12px; font-weight:600;")
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)

        local_hint = QLabel("Без ключа доступна локальная нарезка: те же параметры, но моменты распределяются равномерно, без анализа смысла.")
        local_hint.setWordWrap(True)
        local_hint.setObjectName("hint")
        layout.addWidget(local_hint)
        layout.addWidget(_hline())

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.even_button = _button("Нарезать равные части", "tool")
        self.cancel_button = _button("Отмена", "ghost")
        self.ai_button = _button("ИИ-подбор моментов", "ai")
        buttons.addWidget(self.even_button)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.ai_button)
        layout.addLayout(buttons)

        self.cancel_button.clicked.connect(self.reject)
        self.ai_button.clicked.connect(self._accept_ai)
        self.even_button.clicked.connect(self._accept_even)
        if not project.video_clips:
            self.ai_button.setEnabled(False)
            self.even_button.setEnabled(False)
            self.error_label.setText("В проекте пока нет видео.")
            self.error_label.setVisible(True)

    def _target_warning(self, clip) -> str:
        target = float(self.target_spin.value())
        if target > clip.duration + 0.01:
            return f"Длина момента больше выбранного клипа ({clip.duration:.1f} с). Уменьшите длительность или выберите другой клип."
        available = clip.duration
        count = int(self.count_spin.value())
        if count > 1 and target * count > available + target * 0.5:
            # Не запрещаем: ИИ может выбрать меньше моментов; просто поясняем.
            pass
        return ""

    def _selected_clip(self):
        cid = self.source_combo.currentData()
        for clip in self.project.video_clips:
            if clip.id == cid:
                return clip
        return None

    def _accept_ai(self) -> None:
        key = self.key_edit.text().strip()
        clip = self._selected_clip()
        if not key:
            self.error_label.setText("Укажите API-ключ DeepSeek или выберите локальную нарезку без ИИ.")
            self.error_label.setVisible(True)
            self.key_edit.setFocus()
            return
        if clip is None:
            self.error_label.setText("Выберите видео для нарезки.")
            self.error_label.setVisible(True)
            return
        warning = self._target_warning(clip)
        if warning:
            self.error_label.setText(warning)
            self.error_label.setVisible(True)
            return
        self.result_data = {
            "engine": "ai",
            "clip_id": clip.id,
            "target_duration": float(self.target_spin.value()),
            "max_clips": int(self.count_spin.value()),
            "placement": "after" if self.after_radio.isChecked() else "replace",
            "api_key": key,
            "remember_key": self.remember_key.isChecked(),
        }
        self.accept()

    def _accept_even(self) -> None:
        clip = self._selected_clip()
        if clip is None:
            return
        warning = self._target_warning(clip)
        if warning:
            self.error_label.setText(warning)
            self.error_label.setVisible(True)
            return
        self.result_data = {
            "engine": "even",
            "clip_id": clip.id,
            "target_duration": float(self.target_spin.value()),
            "max_clips": int(self.count_spin.value()),
            "placement": "after" if self.after_radio.isChecked() else "replace",
        }
        self.accept()


class AIConfirmDialog(QDialog):
    """Показать выбранные ИИ/локальные моменты перед применением."""

    def __init__(self, clip, plan: list[dict], placement: str, engine: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Проверьте моменты")
        self.setModal(True)
        self.setMinimumWidth(570)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 22)
        layout.setSpacing(11)
        title_text = "ИИ выбрал лучшие моменты" if engine == "ai" else "Моменты для нарезки"
        layout.addWidget(_title(title_text))
        layout.addWidget(_subtitle(
            f"Исходный клип: {clip.title}. Проверьте границы — затем нажмите «Применить». "
            "Действие можно отменить кнопкой «Отменить» или Ctrl+Z."
        ))
        listing = QListWidget()
        listing.setWordWrap(True)
        listing.setSpacing(4)
        listing.setMinimumHeight(190)
        for i, item in enumerate(plan, 1):
            start = float(item.get("start", 0))
            end = float(item.get("end", 0))
            reason = str(item.get("reason") or "").strip()
            text = f"{i:02d}   {fmt_time(start)} — {fmt_time(end)}   ·   {end - start:.1f} с"
            if reason:
                text += f"\n       {reason}"
            li = QListWidgetItem(text)
            li.setSizeHint(QSize(0, 48 if reason else 30))
            listing.addItem(li)
        layout.addWidget(listing)
        total = sum(float(i.get("end", 0)) - float(i.get("start", 0)) for i in plan)
        action = "заменить выбранный клип" if placement == "replace" else "добавить после выбранного клипа"
        summary = QLabel(f"<span style='color:{MUTED};'>Будет выбрано {len(plan)} фрагм. · {total:.1f} с из {clip.duration:.1f} с · {action}</span>")
        summary.setWordWrap(True)
        layout.addWidget(summary)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = _button("Отмена", "ghost")
        apply_btn = _button("Применить", "primary")
        cancel_btn.clicked.connect(self.reject)
        apply_btn.clicked.connect(self.accept)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(apply_btn)
        layout.addLayout(buttons)


class SubtitleStyleDialog(QDialog):
    """Редактор стиля субтитров: размер, цвета, обводка, разбивка и позиция."""

    def __init__(self, style: SubtitleStyle, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Стиль субтитров")
        self.setModal(True)
        self.setMinimumWidth(530)
        self.style = copy.deepcopy(style)
        self._colors = {
            "text_color": style.text_color,
            "highlight_color": style.highlight_color,
            "outline_color": style.outline_color,
        }
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 22)
        layout.setSpacing(12)
        layout.addWidget(_title("Стиль субтитров"))
        layout.addWidget(_subtitle(
            "Слова крупные, жирные, с обводкой. Активное слово подсвечивается цветом — как в примере. "
            "Положение можно менять здесь или перетаскиванием субтитра прямо в превью."
        ))

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(9)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        grid.addWidget(_field_label("РАЗМЕР ШРИФТА"), 0, 0)
        self.size_spin = QSpinBox()
        self.size_spin.setRange(36, 160)
        self.size_spin.setValue(int(round(style.font_size)))
        self.size_spin.setSuffix(" px")
        grid.addWidget(self.size_spin, 0, 1)

        self.uppercase_check = QCheckBox("ЗАГЛАВНЫМИ")
        self.uppercase_check.setChecked(style.uppercase)
        grid.addWidget(self.uppercase_check, 0, 2, 1, 2)

        grid.addWidget(_field_label("ЦВЕТА"), 1, 0)
        color_row = QHBoxLayout()
        color_row.setSpacing(7)
        for key, caption in (
            ("text_color", "Текст"),
            ("highlight_color", "Активное слово"),
            ("outline_color", "Обводка"),
        ):
            holder = QVBoxLayout()
            holder.setSpacing(3)
            btn = QPushButton()
            btn.setFixedSize(70, 28)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Выбрать цвет: {caption}")
            btn.clicked.connect(lambda checked=False, k=key, c=caption: self._pick_color(k, c))
            holder.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
            cap = QLabel(caption)
            cap.setStyleSheet(f"color:{MUTED}; font-size:10px;")
            cap.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            holder.addWidget(cap)
            color_row.addLayout(holder)
            setattr(self, f"_{key}_btn", btn)
        color_row.addStretch(1)
        grid.addLayout(color_row, 1, 1, 1, 3)

        grid.addWidget(_field_label("ОБВОДКА"), 2, 0)
        self.outline_spin = QDoubleSpinBox()
        self.outline_spin.setRange(0.0, 14.0)
        self.outline_spin.setSingleStep(0.5)
        self.outline_spin.setDecimals(1)
        self.outline_spin.setValue(style.outline_width)
        self.outline_spin.setSuffix(" px")
        grid.addWidget(self.outline_spin, 2, 1)
        grid.addWidget(_field_label("ТЕНЬ"), 2, 2)
        self.shadow_spin = QDoubleSpinBox()
        self.shadow_spin.setRange(0.0, 10.0)
        self.shadow_spin.setSingleStep(0.5)
        self.shadow_spin.setDecimals(1)
        self.shadow_spin.setValue(style.shadow)
        self.shadow_spin.setSuffix(" px")
        grid.addWidget(self.shadow_spin, 2, 3)

        grid.addWidget(_field_label("СЛОВ В СТРОКЕ"), 3, 0)
        self.words_spin = QSpinBox()
        self.words_spin.setRange(1, 8)
        self.words_spin.setValue(style.max_words)
        grid.addWidget(self.words_spin, 3, 1)
        grid.addWidget(_field_label("СИМВОЛОВ В СТРОКЕ"), 3, 2)
        self.chars_spin = QSpinBox()
        self.chars_spin.setRange(8, 40)
        self.chars_spin.setValue(style.max_chars)
        grid.addWidget(self.chars_spin, 3, 3)

        grid.addWidget(_field_label("ПОЗИЦИЯ X"), 4, 0)
        self.pos_x_spin = QDoubleSpinBox()
        self.pos_x_spin.setRange(3.0, 97.0)
        self.pos_x_spin.setDecimals(0)
        self.pos_x_spin.setSingleStep(1.0)
        self.pos_x_spin.setSuffix(" %")
        self.pos_x_spin.setValue(style.position_x * 100.0)
        grid.addWidget(self.pos_x_spin, 4, 1)
        grid.addWidget(_field_label("ПОЗИЦИЯ Y"), 4, 2)
        self.pos_y_spin = QDoubleSpinBox()
        self.pos_y_spin.setRange(3.0, 97.0)
        self.pos_y_spin.setDecimals(0)
        self.pos_y_spin.setSingleStep(1.0)
        self.pos_y_spin.setSuffix(" %")
        self.pos_y_spin.setValue(style.position_y * 100.0)
        grid.addWidget(self.pos_y_spin, 4, 3)

        layout.addLayout(grid)
        reset_row = QHBoxLayout()
        reset_btn = _button("Сбросить позицию (50% / 74%)", "ghost")
        reset_btn.clicked.connect(self._reset_position)
        reset_row.addWidget(reset_btn)
        reset_row.addStretch(1)
        layout.addLayout(reset_row)
        layout.addWidget(_hline())

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = _button("Отмена", "ghost")
        ok_btn = _button("Применить стиль", "primary")
        cancel_btn.clicked.connect(self.reject)
        ok_btn.clicked.connect(self._accept)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)
        self._refresh_swatches()

    def _refresh_swatches(self) -> None:
        for key in ("text_color", "highlight_color", "outline_color"):
            btn = getattr(self, f"_{key}_btn")
            color = self._colors[key]
            btn.setStyleSheet(
                f"QPushButton {{ background:{color}; border:2px solid #3D4A63; border-radius:7px; padding:0; }}"
                f"QPushButton:hover {{ border-color:#FFE04A; }}"
            )

    def _pick_color(self, key: str, caption: str) -> None:
        chosen = QColorDialog.getColor(QColor(self._colors[key]), self, f"Цвет: {caption}")
        if chosen.isValid():
            self._colors[key] = chosen.name(QColor.NameFormat.HexRgb).upper()
            self._refresh_swatches()

    def _reset_position(self) -> None:
        self.pos_x_spin.setValue(50.0)
        self.pos_y_spin.setValue(74.0)

    def _accept(self) -> None:
        self.style.font_size = float(self.size_spin.value())
        self.style.uppercase = self.uppercase_check.isChecked()
        self.style.text_color = self._colors["text_color"]
        self.style.highlight_color = self._colors["highlight_color"]
        self.style.outline_color = self._colors["outline_color"]
        self.style.outline_width = float(self.outline_spin.value())
        self.style.shadow = float(self.shadow_spin.value())
        self.style.max_words = int(self.words_spin.value())
        self.style.max_chars = int(self.chars_spin.value())
        self.style.position_x = float(self.pos_x_spin.value()) / 100.0
        self.style.position_y = float(self.pos_y_spin.value()) / 100.0
        self.accept()

    def result_style(self) -> SubtitleStyle:
        return self.style


class RecordDialog(QDialog):
    """Запись голоса с микрофона во временный WAV; после «Стоп» путь доступен в result_path."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Запись озвучки")
        self.setModal(True)
        self.setMinimumWidth(480)
        self.result_path: str | None = None
        self._started = False
        self._done = False
        recordings = cache_dir() / "recordings"
        recordings.mkdir(parents=True, exist_ok=True)
        self._wav_path = recordings / f"voice_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 22)
        layout.setSpacing(12)
        layout.addWidget(_title("Запись озвучки"))
        layout.addWidget(_subtitle(
            "Говорите в микрофон. После остановки запись появится на аудиодорожке, "
            "а субтитры из неё можно будет распознать одной кнопкой."
        ))
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 16, 18, 16)
        card_layout.setSpacing(9)
        row = QHBoxLayout()
        self.dot = QLabel("")
        self.dot.setFixedSize(11, 11)
        self._set_dot(MUTED)
        self.state_label = QLabel("Подготовка микрофона…")
        self.state_label.setStyleSheet("font-weight:800; font-size:13px;")
        row.addWidget(self.dot)
        row.addWidget(self.state_label, 1)
        self.time_label = QLabel("00:00.0")
        time_font = QFont("Consolas", 20)
        time_font.setBold(True)
        self.time_label.setFont(time_font)
        self.time_label.setStyleSheet(f"color:{TEXT};")
        row.addWidget(self.time_label)
        card_layout.addLayout(row)
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedHeight(8)
        card_layout.addWidget(self.level_bar)
        self.device_label = QLabel("Микрофон: определяется…")
        self.device_label.setObjectName("hint")
        self.device_label.setWordWrap(True)
        card_layout.addWidget(self.device_label)
        layout.addWidget(card)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color:{DANGER}; font-weight:600;")
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        self.cancel_button = _button("Отмена", "ghost")
        self.stop_button = _button("Остановить и вставить", "record")
        self.stop_button.setEnabled(False)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)
        self.cancel_button.clicked.connect(self.reject)
        self.stop_button.clicked.connect(self._stop)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)

        try:
            from ..recorder import AudioRecorder
        except Exception as exc:  # noqa: BLE001
            self._recorder = None
            self._show_error(f"Модуль записи недоступен: {exc}")
            return
        self._recorder = AudioRecorder(self)
        self._recorder.level_changed.connect(self._on_level)
        self._recorder.error.connect(self._on_recorder_error)
        self._recorder.finished.connect(self._on_recorder_finished)
        try:
            self.device_label.setText("Микрофон: " + (self._recorder.device_name() or "по умолчанию"))
        except Exception:  # noqa: BLE001
            self.device_label.setText("Микрофон: по умолчанию")
        QTimer.singleShot(120, self._start)

    def _start(self) -> None:
        if self._recorder is None or self._done:
            return
        try:
            ok = self._recorder.start(str(self._wav_path))
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"Не удалось начать запись: {exc}")
            return
        if not ok:
            # Ошибка обычно приходит сигналом error; если нет — показываем общую.
            if not self.error_label.isVisible():
                self._show_error("Не удалось начать запись. Проверьте микрофон и разрешение Windows.")
            return
        self._started = True
        self._timer.start()
        self.stop_button.setEnabled(True)
        self.state_label.setText("Идёт запись…")
        self._set_dot(DANGER)

    def _set_dot(self, color: str) -> None:
        self.dot.setStyleSheet(f"background:{color}; border-radius:5px; min-width:11px; max-width:11px; min-height:11px; max-height:11px;")

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)
        self.state_label.setText("Запись не сохранена" if self._started else "Запись не началась")
        self._set_dot(MUTED)
        self._timer.stop()
        self.stop_button.setEnabled(False)

    def _on_recorder_error(self, message: str) -> None:
        if self._done:
            return
        self._show_error(message or "Ошибка записи с микрофона.")

    def _on_recorder_finished(self, path: str) -> None:
        if self._done:
            return
        try:
            if path and Path(path).exists() and Path(path).stat().st_size > 100:
                self.result_path = str(path)
                self._done = True
                self._timer.stop()
                self.accept()
        except OSError:
            pass

    def _on_level(self, level: float) -> None:
        self.level_bar.setValue(max(0, min(100, int(float(level) * 100))))

    def _tick(self) -> None:
        if self._recorder is None:
            return
        try:
            seconds = float(self._recorder.elapsed_seconds)
        except Exception:  # noqa: BLE001
            seconds = 0.0
        self.time_label.setText(f"{int(seconds // 60):02d}:{seconds % 60:04.1f}")

    def _stop(self) -> None:
        if self._recorder is None or self._done:
            return
        self.stop_button.setEnabled(False)
        self.state_label.setText("Сохраняем запись…")
        try:
            path = self._recorder.stop()
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"Не удалось сохранить запись: {exc}")
            return
        if self._done:
            return
        self._timer.stop()
        if path and Path(path).exists() and Path(path).stat().st_size > 100:
            self._on_recorder_finished(path)
        else:
            self.result_path = None
            if not self.error_label.isVisible():
                self._show_error("Запись не удалась или получилась слишком короткой. Проверьте микрофон и попробуйте ещё раз.")

    def reject(self) -> None:
        if self._done:
            super().reject()
            return
        self._cleanup_recording()
        super().reject()

    def _cleanup_recording(self) -> None:
        self._timer.stop()
        if self._recorder is not None:
            try:
                if self._recorder.is_recording:
                    self._recorder.cancel()
            except Exception:  # noqa: BLE001
                pass
        if self.result_path is None:
            try:
                Path(self._wav_path).unlink(missing_ok=True)
            except OSError:
                pass

    def closeEvent(self, event) -> None:
        if not self._done:
            self._cleanup_recording()
        event.accept()


class SettingsDialog(QDialog):
    """Настройки DeepSeek, распознавания и автообновления."""

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Настройки")
        self.setModal(True)
        self.setMinimumWidth(540)
        self._result: dict | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 22)
        layout.setSpacing(12)
        layout.addWidget(_title("Настройки"))
        layout.addWidget(_subtitle("Ключи и параметры хранятся только на этом компьютере, в профиле пользователя. В репозиторий они не попадают."))

        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(9)
        form.setColumnStretch(1, 1)
        form.addWidget(_field_label("API DEEPSEEK"), 0, 0, Qt.AlignmentFlag.AlignTop)
        api_box = QVBoxLayout()
        api_box.setSpacing(6)
        self.key_edit = QLineEdit(str(config.get("api_key") or ""))
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("sk-…")
        api_box.addWidget(self.key_edit)
        show = QCheckBox("Показать ключ")
        show.toggled.connect(lambda on: self.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        api_box.addWidget(show)
        api_box.addWidget(QLabel('<a href="https://platform.deepseek.com/api_keys" style="color:#FFE04A;">Получить ключ на platform.deepseek.com →</a>'))
        form.addLayout(api_box, 0, 1, 1, 3)

        form.addWidget(_field_label("АДРЕС API"), 1, 0)
        self.base_edit = QLineEdit(str(config.get("api_base") or DEFAULTS["api_base"]))
        form.addWidget(self.base_edit, 1, 1, 1, 3)
        form.addWidget(_field_label("МОДЕЛЬ"), 2, 0)
        self.model_edit = QLineEdit(str(config.get("api_model") or DEFAULTS["api_model"]))
        form.addWidget(self.model_edit, 2, 1, 1, 3)

        form.addWidget(_field_label("ЯЗЫК РЕЧИ"), 3, 0)
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Определять автоматически", "")
        self.lang_combo.addItem("Русский", "ru")
        self.lang_combo.addItem("English", "en")
        lang_idx = self.lang_combo.findData(str(config.get("whisper_language") or ""))
        if lang_idx >= 0:
            self.lang_combo.setCurrentIndex(lang_idx)
        form.addWidget(self.lang_combo, 3, 1, 1, 3)

        self.auto_update_check = QCheckBox("Проверять обновления VertCut на GitHub при запуске")
        self.auto_update_check.setChecked(bool(config.get("auto_update_check", True)))
        form.addWidget(self.auto_update_check, 4, 0, 1, 4)
        layout.addLayout(form)
        hint = QLabel("Распознавание речи работает локально (faster-whisper small). В DeepSeek отправляется только текст расшифровки при ИИ-нарезке.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addWidget(_hline())
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = _button("Отмена", "ghost")
        ok_btn = _button("Сохранить", "primary")
        cancel_btn.clicked.connect(self.reject)
        ok_btn.clicked.connect(self._accept)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

    def _accept(self) -> None:
        key = self.key_edit.text().strip()
        base = self.base_edit.text().strip().rstrip("/") or DEFAULTS["api_base"]
        if base and not base.lower().startswith(("http://", "https://")):
            QMessageBox.warning(self, "Настройки", "Адрес API должен начинаться с https:// или http://.")
            return
        self._result = {
            "api_key": key,
            "api_base": base,
            "api_model": self.model_edit.text().strip() or DEFAULTS["api_model"],
            "whisper_language": str(self.lang_combo.currentData() or ""),
            "auto_update_check": self.auto_update_check.isChecked(),
        }
        self.accept()

    def result_values(self) -> dict:
        return self._result or {}


class UpdateDialog(QDialog):
    """Предложение установить новую версию из GitHub Releases."""

    def __init__(self, info: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обновление VertCut")
        self.setModal(True)
        self.setMinimumWidth(540)
        self.info = info
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 22)
        layout.setSpacing(11)
        layout.addWidget(_title(f"Доступна версия {info.get('latest', '?')}"))
        layout.addWidget(_subtitle(f"У вас установлена {info.get('current', APP_VERSION)}. Новая версия опубликована в GitHub Releases."))
        notes = QPlainTextEdit()
        notes.setReadOnly(True)
        notes.setPlainText(str(info.get("notes") or "Описание изменений не указано.")[:3000])
        notes.setMinimumHeight(150)
        notes.setStyleSheet(f"background:#0B0F17; color:{TEXT}; border:1px solid {BORDER}; border-radius:10px; padding:8px;")
        layout.addWidget(notes)
        size = float(info.get("asset_size") or 0) / 1048576.0
        details = QLabel(f"Установщик: {info.get('asset_name', '—')}  ·  {size:.1f} МБ")
        details.setObjectName("hint")
        layout.addWidget(details)
        link = QLabel(f'<a href="{info.get("html_url") or "https://github.com/Freresk/vertcut/releases"}" style="color:#FFE04A;">Открыть релиз на GitHub →</a>')
        link.setOpenExternalLinks(True)
        layout.addWidget(link)
        hint = QLabel("После загрузки приложение закроется, установщик обновит файлы и запустит новую версию. Проекты и настройки сохранятся.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addWidget(_hline())
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        later_btn = _button("Позже", "ghost")
        now_btn = _button("Скачать и установить", "primary")
        later_btn.clicked.connect(self.reject)
        now_btn.clicked.connect(self.accept)
        buttons.addWidget(later_btn)
        buttons.addWidget(now_btn)
        layout.addLayout(buttons)


class ExtractAudioDialog(QDialog):
    """Параметры извлечения звука из выбранного видеофрагмента."""

    def __init__(self, clip_title: str, video_start: float, audio_duration: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Извлечь звук из видео")
        self.setModal(True)
        self.setMinimumWidth(540)
        self.clip_title = clip_title
        self.video_start = max(0.0, float(video_start))
        self.audio_duration = max(0.0, float(audio_duration))
        self.can_align = True  # звук всегда встаёт на отдельную дорожку синхронно с видео
        self.result_data: dict | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 22)
        layout.setSpacing(11)
        layout.addWidget(_title("Извлечь звук из видео"))
        layout.addWidget(_subtitle(
            f"Видео: {clip_title}. Звук будет извлечён из выбранного фрагмента с учётом обрезки "
            "в WAV 48 кГц, stereo (PCM 16 бит)."
        ))

        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(14, 11, 14, 12)
        cv.setSpacing(8)
        self.add_radio = QRadioButton("Добавить в аудиоряд как озвучку")
        self.add_radio.setChecked(True)
        self.save_radio = QRadioButton("Сохранить только в WAV-файл…")
        self.group = QButtonGroup(self)
        self.group.addButton(self.add_radio)
        self.group.addButton(self.save_radio)
        cv.addWidget(self.add_radio)
        self.placement_label = QLabel("")
        self.placement_label.setWordWrap(True)
        self.placement_label.setStyleSheet("color:#8997B0; font-size:11px; margin-left: 24px;")
        cv.addWidget(self.placement_label)
        cv.addWidget(self.save_radio)
        self.save_hint = QLabel("Файл WAV будет сохранён туда, куда вы укажете. Проект и звук исходного видео не изменятся.")
        self.save_hint.setWordWrap(True)
        self.save_hint.setStyleSheet("color:#8997B0; font-size:11px; margin-left: 24px;")
        cv.addWidget(self.save_hint)
        self.mute_check = QCheckBox("Отключить звук исходного видео (чтобы не было дубля)")
        self.mute_check.setChecked(True)
        self.mute_check.setEnabled(True)
        cv.addWidget(self.mute_check)
        layout.addWidget(card)

        self._add_text = (
            f"Звук встанет на новую отдельную звуковую дорожку и совпадёт с видео "
            f"на таймлайне (начало {video_start:.2f} с). Остальные звуки продолжат играть параллельно."
        )
        self.save_radio.toggled.connect(self._update_state)
        self.add_radio.toggled.connect(self._update_state)
        self._update_state()
        layout.addWidget(_hline())

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = _button("Отмена", "ghost")
        extract_btn = _button("Извлечь звук", "primary")
        cancel_btn.clicked.connect(self.reject)
        extract_btn.clicked.connect(self._accept)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(extract_btn)
        layout.addLayout(buttons)

    def _update_state(self) -> None:
        add = self.add_radio.isChecked()
        self.placement_label.setText(self._add_text)
        self.placement_label.setVisible(add)
        self.save_hint.setVisible(not add)
        self.mute_check.setVisible(add)
        self.mute_check.setEnabled(add and self.can_align)
        if not add:
            self.mute_check.setChecked(False)
        elif self.can_align:
            self.mute_check.setChecked(True)

    def _accept(self) -> None:
        add = self.add_radio.isChecked()
        self.result_data = {
            "mode": "add" if add else "save",
            "mute": bool(add and self.can_align and self.mute_check.isChecked()),
        }
        self.accept()
