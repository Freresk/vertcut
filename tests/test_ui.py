"""Интеграционные тесты интерфейса VertCut в offscreen-режиме (Qt, без реальных диалогов)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QDialog

from vertcut import media
from vertcut.paths import find_tool
from vertcut.project import Caption, CaptionWord, Project, add_audio, add_video, load_project, set_captions
from vertcut.theme import apply_theme


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    yield app


@pytest.fixture(scope="module")
def demo_media(tmp_path_factory):
    d = tmp_path_factory.mktemp("vertcut-ui-media")
    ff = str(find_tool("ffmpeg"))

    def make_video(name: str, color: str, seconds: float):
        out = d / name
        subprocess.run(
            [ff, "-y", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", f"color=c={color}:s=360x640:r=30:d={seconds}",
             "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=44100:duration={seconds}",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-shortest", str(out)],
            check=True,
        )
        return out

    def make_wav(name: str, seconds: float, freq: int = 440):
        out = d / name
        subprocess.run(
            [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", f"sine=frequency={freq}:sample_rate=44100:duration={seconds}",
             "-c:a", "pcm_s16le", str(out)],
            check=True,
        )
        return out

    blue = make_video("blue.mp4", "0x1E3A8A", 2.0)
    green = make_video("green.mp4", "0x14532D", 1.5)
    long = make_video("long.mp4", "0x1E3A8A", 6.0)
    voice = make_wav("voice.wav", 2.0, 440)
    music = make_wav("music.wav", 2.0, 220)
    return {"blue": blue, "green": green, "long": long, "voice": voice, "music": music}


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("VERTCUT_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("VERTCUT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("VERTCUT_NO_AUTO_UPDATE", "1")
    from vertcut.ui.main_window import MainWindow

    w = MainWindow()
    w.resize(1500, 960)
    w.show()
    qapp.processEvents()
    yield w
    w._allow_close = True
    w._pending_snapshot = None
    w.close()
    qapp.processEvents()


def pump(app, ms: int = 80) -> None:
    from PySide6.QtTest import QTest

    QTest.qWait(ms)
    app.processEvents()


def add_demo(window, media_files, caps: bool = False):
    # Базовая заготовка для большинства UI-тестов: две части основного видеоряда V1.
    # (Кнопка «+ Видео» теперь кладёт каждое следующее видео сразу поверх на V2+.)
    add_video(window.project, str(media_files["blue"].resolve()), 2.0, "blue")
    add_video(window.project, str(media_files["green"].resolve()), 1.5, "green")
    window._refresh_all()
    window._add_audio_files([str(media_files["voice"])], "voice")
    if caps:
        clip = window.project.audio_clips[0]
        set_captions(window.project, clip.id, [
            Caption(0.0, 1.9, "привет мир", [
                CaptionWord(0.1, 0.8, "привет"),
                CaptionWord(0.85, 1.6, "мир"),
            ]),
        ])
        window._refresh_all()


def test_add_media_updates_ui_and_inspector(window, qapp, demo_media):
    add_demo(window, demo_media, caps=True)
    p = window.project
    assert p.video_duration == pytest.approx(3.5)
    assert p.audio_duration == pytest.approx(2.0)
    assert len(p.video_clips) == 2 and len(p.audio_clips) == 1
    assert window.inspector_stack.currentIndex() == 2  # выбран последний добавленный аудиоклип
    assert "00:03.5" in window.chip_video.text()
    assert "00:02.0" in window.chip_audio.text()
    assert "00:03.5" in window.chip_total.text()
    assert window.audio_cc_check.isChecked()
    assert "Распознано фраз: 1" in window.audio_cc_info.text()
    assert window.dirty is True
    assert window.btn_delete.isEnabled()
    assert window.undo_btn.isEnabled()
    assert window.play_btn.isEnabled()
    # Выбор видеоклипа переключает страницу свойств.
    vid = p.video_clips[0]
    window._on_timeline_selection(vid.id)
    assert window.inspector_stack.currentIndex() == 1
    assert window.video_title_label.text() == "blue"
    assert window.video_out_spin.value() == pytest.approx(2.0)
    # Название проекта меняется и попадает в заголовок окна.
    window.project_name_edit.setText("Мой Shorts")
    window.project_name_edit.editingFinished.emit()
    assert p.name == "Мой Shorts"
    assert "Мой Shorts" in window.windowTitle()


def test_audio_waveform_loads_in_background(window, qapp, demo_media):
    add_demo(window, demo_media)
    path = str(demo_media["voice"].resolve())
    canvas = window.timeline.canvas
    for _ in range(50):
        if canvas.waveform_for(path):
            break
        pump(qapp, 100)
    peaks = canvas.waveform_for(path)
    assert peaks and len(peaks) == 1000
    assert max(peaks) > 0.2


def test_inspector_trim_split_undo_redo(window, qapp, demo_media):
    add_demo(window, demo_media)
    p = window.project
    vid = p.video_clips[0]
    window._on_timeline_selection(vid.id)
    window.video_in_spin.setValue(0.4)
    window.video_out_spin.setValue(1.4)
    assert window.video_apply_btn.isEnabled()
    window._apply_trim("video")
    assert vid.in_point == pytest.approx(0.4)
    assert vid.out_point == pytest.approx(1.4)
    # Свободный таймлайн: обрезка слева сдвигает старт V1, но не двигает второй клип.
    assert vid.start == pytest.approx(0.4) and vid.duration == pytest.approx(1.0)
    assert p.video_duration == pytest.approx(3.5)
    assert window.dirty
    before_undo = len(window.undo_stack)
    window.video_in_spin.setValue(0.8)
    window.video_out_spin.setValue(1.4)
    window._apply_trim("video")
    assert vid.start == pytest.approx(0.8) and vid.duration == pytest.approx(0.6)
    assert p.video_duration == pytest.approx(3.5)
    window._seek_to(1.1)  # внутри первого клипа теперь 0.8..1.4 на таймлайне
    assert window.selected_id == vid.id
    window._split_selected()
    assert len(p.video_clips) == 3
    assert window.selected_id == p.video_clips[1].id
    assert window.undo_btn.isEnabled()
    window._undo()
    assert len(window.project.video_clips) == 2
    assert window.redo_btn.isEnabled()
    window._redo()
    assert len(window.project.video_clips) == 3
    # Undo возвращает и обрезку, и проект в целом.
    for _ in range(4):
        if not window.undo_stack:
            break
        window._undo()
    assert len(window.project.video_clips) == 2
    # Ctrl+Z не должен срабатывать, пока фокус в текстовом поле.
    text = window.project_name_edit
    text.setFocus()
    qapp.processEvents()
    window._undo()
    assert len(window.project.video_clips) == 2


def test_delete_duplicate_join_reorder_via_ui(window, qapp, demo_media):
    add_demo(window, demo_media)
    p = window.project
    vid = p.video_clips[0]
    window._on_timeline_selection(vid.id)
    window._duplicate_selected()
    assert len(p.video_clips) == 3
    dup_id = window.selected_id
    window._reorder_selected(-1)
    assert p.video_clips[0].id == dup_id
    window._delete_selected()
    assert len(p.video_clips) == 2
    # Свободный таймлайн: вернём оставшийся синий клип в начало, чтобы зелёный шёл следом.
    assert window.project.move_clip(window.project.video_clips[0].id, 0.0, track=0)
    window._refresh_all()
    # Разрезать и склеить обратно.
    window._on_timeline_selection(p.video_clips[0].id)
    window._seek_to(1.0)
    window._split_selected()
    assert len(p.video_clips) == 3
    right_id = window.selected_id
    assert window.btn_join.isEnabled()
    window._join_selected()
    assert len(p.video_clips) == 2
    assert window.selected_id != right_id
    assert window.project.video_clips[0].duration == pytest.approx(2.0)


def test_per_clip_and_global_caption_switches(window, qapp, demo_media):
    add_demo(window, demo_media, caps=True)
    p = window.project
    audio = p.audio_clips[0]
    window._on_timeline_selection(audio.id)
    window._seek_to(0.4)
    pump(qapp, 60)
    geo = window.preview.caption_geometry()
    assert geo is not None, "На 0.4 с субтитр должен быть виден в превью"
    assert p.active_caption(0.4)["active_word"] == 0
    # Выключаем субтитры только у этого фрагмента.
    window.audio_cc_check.setChecked(False)
    assert audio.captions_enabled is False
    assert window.preview.caption_geometry() is None
    assert "Субтитры выключены" in window.subtitle_info_label.text() or "выключены" in window.subtitle_info_label.text()
    window._undo()
    assert window.project.audio_clips[0].captions_enabled is True
    # Глобальный показ.
    window.global_cc_check.setChecked(False)
    assert window.project.subtitles_enabled is False
    assert window.preview.caption_geometry() is None
    assert "Показ выключен" in window.subtitle_info_label.text()
    window.global_cc_check.setChecked(True)
    window._seek_to(0.4)
    pump(qapp, 60)
    assert window.preview.caption_geometry() is not None


def _mouse(kind, widget, x, y, button=Qt.MouseButton.LeftButton, buttons=None):
    if buttons is None:
        buttons = Qt.MouseButton.LeftButton if kind != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton
    local = QPointF(x, y)
    glob = QPointF(widget.mapToGlobal(local.toPoint()))
    ev = QMouseEvent(kind, local, glob, button, buttons, Qt.KeyboardModifier.NoModifier)
    return ev


def test_drag_caption_in_preview_moves_it_and_undo_restores(window, qapp, demo_media):
    add_demo(window, demo_media, caps=True)
    p = window.project
    window._on_timeline_selection(p.audio_clips[0].id)
    window._seek_to(0.3)
    pump(qapp, 120)
    geo = window.preview.caption_geometry()
    assert geo is not None
    start_x, start_y = geo.hit_rect.center().x(), geo.hit_rect.center().y()
    before_undo = len(window.undo_stack)
    window.preview.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, window.preview, start_x, start_y))
    window.preview.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, window.preview, start_x + 25, start_y - 22,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    window.preview.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, window.preview, start_x + 25, start_y - 22,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    style = p.subtitle_style
    assert style.position_x > 0.5
    assert style.position_y < 0.74
    assert window.dirty
    assert len(window.undo_stack) == before_undo + 1
    window._undo()
    style2 = window.project.subtitle_style
    assert style2.position_x == pytest.approx(0.5)
    assert style2.position_y == pytest.approx(0.74)


def test_drag_timeline_edge_trims_clip(window, qapp, demo_media):
    add_demo(window, demo_media)
    window.timeline.fit_to_width()
    pump(qapp, 80)
    p = window.project
    canvas = window.timeline.canvas
    vid = p.video_clips[0]
    item = canvas._find_layout(vid.id)
    assert item is not None
    rect = item["rect"]
    x = rect.right() - 1.0
    y = rect.center().y()
    undo_before = len(window.undo_stack)
    out_before = vid.out_point
    pps = canvas.px_per_sec
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, canvas, x, y))
    assert canvas._mode == "trim"
    canvas.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, canvas, x - 40, y,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    canvas.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, canvas, x - 40, y,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    assert canvas._mode == ""
    assert vid.out_point == pytest.approx(out_before - 40 / pps, abs=0.08)
    assert len(window.undo_stack) == undo_before + 1
    assert window.dirty
    window._undo()
    assert window.project.video_clips[0].out_point == pytest.approx(out_before)


def test_ai_even_cut_flow_apply_and_undo(window, qapp, demo_media, monkeypatch):
    window.project = Project(name="ИИ-тест")
    add_video(window.project, str(demo_media["long"].resolve()), 6.0, "Длинный")
    add_video(window.project, str(demo_media["green"].resolve()), 1.5, "Зелёный")
    window._refresh_all()
    p = window.project
    first_id = p.video_clips[0].id
    window._on_timeline_selection(first_id)
    clip = p.video_clips[0]
    import vertcut.ui.main_window as mw

    class FakeAI:
        class DialogCode:
            Accepted = QDialog.DialogCode.Accepted

        def __init__(self, project, selected_video, api_key, parent):
            self.result_data = {
                "engine": "even", "clip_id": first_id,
                "target_duration": 3.0, "max_clips": 2, "placement": "replace",
            }

        def exec(self):
            return QDialog.DialogCode.Accepted

    class FakeConfirm:
        class DialogCode:
            Accepted = QDialog.DialogCode.Accepted

        def __init__(self, *args, **kwargs):
            self.args = args

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(mw, "AICutDialog", FakeAI)
    monkeypatch.setattr(mw, "AIConfirmDialog", FakeConfirm)
    old_duration = p.video_duration
    window._ai_cut_dialog()
    assert len(window.project.video_clips) == 3  # 2 момента по 3 с + второй исходный клип
    assert window.project.video_clips[0].out_point - window.project.video_clips[0].in_point == pytest.approx(3.0, abs=0.1)
    assert window.project.video_duration == pytest.approx(old_duration, abs=0.05)
    assert window.undo_btn.isEnabled()
    window._undo()
    assert len(window.project.video_clips) == 2
    assert window.project.video_clips[0].in_point == pytest.approx(0.0)
    assert window.project.video_clips[0].id == clip.id


def test_ai_even_cut_flow_restores_original_first_clip(window, qapp, demo_media, monkeypatch):
    # Отдельный короткий тест, что Undo возвращает исходный id и границы.
    window.project = Project(name="ИИ-тест 2")
    add_video(window.project, str(demo_media["long"].resolve()), 6.0, "Длинный")
    add_video(window.project, str(demo_media["green"].resolve()), 1.5, "Зелёный")
    window._refresh_all()
    original = window.project.video_clips[0]
    orig_id, orig_in, orig_out = original.id, original.in_point, original.out_point
    window._on_timeline_selection(orig_id)
    import vertcut.ui.main_window as mw

    class FakeAI:
        class DialogCode:
            Accepted = QDialog.DialogCode.Accepted

        def __init__(self, *args, **kwargs):
            self.result_data = {"engine": "even", "clip_id": orig_id, "target_duration": 3.0, "max_clips": 2, "placement": "after"}

        def exec(self):
            return QDialog.DialogCode.Accepted

    class FakeConfirm:
        class DialogCode:
            Accepted = QDialog.DialogCode.Accepted

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(mw, "AICutDialog", FakeAI)
    monkeypatch.setattr(mw, "AIConfirmDialog", FakeConfirm)
    window._ai_cut_dialog()
    assert len(window.project.video_clips) == 4
    assert window.project.video_clips[0].id == orig_id
    window._undo()
    assert window.project.video_clips[0].id == orig_id
    assert window.project.video_clips[0].in_point == pytest.approx(orig_in)
    assert window.project.video_clips[0].out_point == pytest.approx(orig_out)
    assert len(window.project.video_clips) == 2


def test_export_from_ui_writes_valid_vertical_mp4(window, qapp, demo_media, tmp_path, monkeypatch):
    add_demo(window, demo_media, caps=True)
    # Пересоберём простой проект: только blue.mp4 (2 с) + звук и субтитр.
    window.project = Project(name="Экспорт-тест")
    add_video(window.project, str(demo_media["blue"].resolve()), 2.0, "Синий")
    a = add_audio(window.project, str(demo_media["voice"].resolve()), 2.0, kind="voice", title="Голос")
    set_captions(window.project, a.id, [Caption(0.0, 1.8, "привет мир", [CaptionWord(0.1, 0.8, "привет"), CaptionWord(0.85, 1.4, "мир")])])
    window.project.audio_clips[0].captions_enabled = True
    window.selected_id = ""
    window.current_time = 0.5
    window._refresh_all()
    out = tmp_path / "result.mp4"

    def fake_execute(title, initial_text, func, cancel_event=None, cancelable=False, pass_progress=True):
        try:
            return "ok", func(lambda value: None)
        except Exception as exc:  # noqa: BLE001
            return "error", str(exc)

    monkeypatch.setattr(window, "_execute_task", fake_execute)
    assert window._export_to_file(str(out), announce=False) is True
    assert out.exists() and out.stat().st_size > 20_000
    info = media.probe_media(out)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (1080, 1920)
    assert abs(info.duration - 2.0) < 0.15
    # В кадре на 0.35 с должны быть жёлтые/белые пиксели сожжённого субтитра на синем фоне.
    frame_png = tmp_path / "frame.png"
    subprocess.run([str(find_tool("ffmpeg")), "-y", "-hide_banner", "-loglevel", "error", "-ss", "0.35", "-i", str(out),
                    "-frames:v", "1", str(frame_png)], check=True)
    im = Image.open(frame_png).convert("RGB")
    lower = im.crop((0, int(im.height * 0.55), im.width, im.height))
    bright = sum(1 for r, g, b in lower.getdata() if r > 200 and g > 180)  # белый или жёлтый текст
    assert bright > 500, "Субтитры не попали в экспортированный кадр"
    # Отключаем общий показ — субтитр не должен появиться (белых пикселей мало).
    window.project.subtitles_enabled = False
    window._refresh_all()
    out2 = tmp_path / "result_nosubs.mp4"
    assert window._export_to_file(str(out2), announce=False) is True
    frame2 = tmp_path / "frame2.png"
    subprocess.run([str(find_tool("ffmpeg")), "-y", "-hide_banner", "-loglevel", "error", "-ss", "0.35", "-i", str(out2),
                    "-frames:v", "1", str(frame2)], check=True)
    im2 = Image.open(frame2).convert("RGB")
    lower2 = im2.crop((0, int(im2.height * 0.55), im2.width, im2.height))
    bright2 = sum(1 for r, g, b in lower2.getdata() if r > 200 and g > 180)
    assert bright2 < 100


def test_save_open_new_project_flow(window, qapp, demo_media, tmp_path, monkeypatch):
    add_demo(window, demo_media)
    window.project.name = "Сохраняемый проект"
    target = tmp_path / "saved.vcut"
    import vertcut.ui.main_window as mw
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    assert window._save_project_as() is True
    assert target.exists()
    assert window.dirty is False
    assert "Сохраняемый проект" in target.read_text(encoding="utf-8")
    # Меняем и открываем сохранённый.
    window.project.video_clips.clear()
    window._refresh_all()
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    window._open_project_path(str(target))
    assert len(window.project.video_clips) == 2
    assert window.project.name == "Сохраняемый проект"
    assert window.dirty is False
    # Новый проект очищает всё.
    window._new_project()
    assert window.project.duration == 0
    assert window.selected_id == ""
    assert not window.undo_stack and not window.redo_stack
    assert not window.dirty


def test_trim_spin_validation_through_ui(window, qapp, demo_media, monkeypatch):
    add_demo(window, demo_media)
    p = window.project
    vid = p.video_clips[0]
    window._on_timeline_selection(vid.id)
    window.video_in_spin.setValue(1.5)
    window.video_out_spin.setValue(0.5)  # перевёрнутый диапазон
    messages = []
    monkeypatch.setattr("vertcut.ui.main_window.QMessageBox.warning", lambda *a, **k: messages.append(a))
    window._apply_trim("video")
    assert messages, "Должно появиться предупреждение о слишком коротком фрагменте"
    assert vid.in_point == 0.0 and vid.out_point == 2.0  # модель не изменилась


def wait_until(qapp, condition, timeout: float = 12.0, step: int = 25) -> bool:
    import time as _time

    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        qapp.processEvents()
        if condition():
            return True
        pump(qapp, step)
    qapp.processEvents()
    return bool(condition())


def _frame_hash(window) -> str:
    image = window.preview._frame
    if image is None or image.isNull():
        return ""
    import hashlib

    return hashlib.md5(bytes(image.constBits())).hexdigest()


def test_preview_proxy_plays_and_seeks_quickly(window, qapp, demo_media):
    """Превью: прокси готовится в фоне, перемотка на паузе быстрая, воспроизведение идёт."""
    add_demo(window, demo_media, caps=True)
    fp = window._current_proxy_fp()
    assert wait_until(qapp, lambda: window._proxy_ready_fp == fp and window._proxy_loaded_fp == fp, 15.0), "Прокси не подготовился"
    proxy = Path(window._proxy_ready_path)
    assert proxy.exists() and proxy.stat().st_size > 1000
    window._seek_to(1.0)
    assert wait_until(qapp, lambda: window.preview._frame is not None, 2.5)
    pump(qapp, 100)
    h1 = _frame_hash(window)
    t0 = time.monotonic()
    window._seek_to(2.8)  # второй клип зелёного цвета — кадр обязан измениться
    changed = wait_until(qapp, lambda: _frame_hash(window) not in ("", h1), 2.0, step=15)
    elapsed = time.monotonic() - t0
    assert changed, "Кадр при перемотке не обновился"
    assert elapsed < 1.0, f"Перемотка слишком медленная: {elapsed:.2f} с"
    assert window.current_time == pytest.approx(2.8)

    window._seek_to(0.2)
    pump(qapp, 150)
    before = window.current_time
    window._toggle_play()
    assert window._playing and window.play_btn._playing is True
    pump(qapp, 1100)
    assert window._playing, "Воспроизведение преждевременно остановилось"
    assert window.current_time > before + 0.55, "Курсор не движется во время воспроизведения"
    window._toggle_play()
    assert not window._playing and window.play_btn._playing is False
    paused = window.current_time
    pump(qapp, 160)
    assert window.current_time == pytest.approx(paused, abs=0.12)


def test_video_source_audio_toggle_changes_project_and_proxy_fingerprint(window, qapp, demo_media):
    add_demo(window, demo_media)
    vid = window.project.video_clips[0]
    window._on_timeline_selection(vid.id)
    assert window.video_source_audio_check.isChecked()
    fp_before = window._current_proxy_fp()
    window.video_source_audio_check.setChecked(False)
    qapp.processEvents()
    assert window.project.video_clips[0].mute_source_audio is True
    assert window._current_proxy_fp() != fp_before
    assert window.dirty
    window._undo()
    assert window.project.video_clips[0].mute_source_audio is False


class _FakeExtractDialog:
    class DialogCode:
        Accepted = QDialog.DialogCode.Accepted

    mode = "add"
    mute = True
    last_args: tuple | None = None

    def __init__(self, title, video_start, audio_duration, parent=None):
        type(self).last_args = (title, video_start, audio_duration, parent)
        self.result_data = {"mode": type(self).mode, "mute": type(self).mute}

    def exec(self):
        return QDialog.DialogCode.Accepted


def _synchronous_task_runner():
    def fake_execute(title, initial_text, func, cancel_event=None, cancelable=False, pass_progress=True):
        try:
            return "ok", func(lambda value: None)
        except Exception as exc:  # noqa: BLE001
            return "error", str(exc)

    return fake_execute


def test_extract_audio_adds_aligned_track_and_undoes(window, qapp, demo_media, monkeypatch):
    import vertcut.ui.main_window as mw

    p = Project(name="Извлечение звука")
    v1 = add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий")
    v2 = add_video(p, str(demo_media["green"].resolve()), 1.5, "Зелёный")
    add_audio(p, str(demo_media["voice"].resolve()), 2.0, kind="voice", title="Голос")
    window.project = p
    window.selected_id = v2.id
    window._refresh_all()
    fake = type("FakeExtract", (_FakeExtractDialog,), {"mode": "add", "mute": True, "last_args": None})
    monkeypatch.setattr(mw, "ExtractAudioDialog", fake)
    monkeypatch.setattr(window, "_execute_task", _synchronous_task_runner())
    messages = []
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: messages.append(("warning", a)))
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *a, **k: messages.append(("info", a)))
    window._extract_audio_from_selected()
    qapp.processEvents()
    assert not messages, messages
    assert fake.last_args is not None
    # Аудиоряд был ровно 2.0 с, видео №2 начинается в 2.0 с — вставка синхронная, без тишины.
    assert len(window.project.audio_clips) == 2
    extracted = window.project.audio_clips[-1]
    assert extracted.kind == "voice" and extracted.captions_enabled is True
    assert "— звук" in extracted.title
    assert window.project.start_of(extracted.id) == pytest.approx(2.0)
    assert Path(extracted.path).exists() and Path(extracted.path).stat().st_size > 1000
    assert window.project.video_clips[1].mute_source_audio is True
    assert window.selected_id == extracted.id
    assert window.current_time == pytest.approx(2.0)
    assert window.dirty and window.undo_btn.isEnabled()
    window._undo()
    assert window.project.video_clips[1].mute_source_audio is False
    assert len(window.project.audio_clips) == 1


def test_extract_audio_creates_separate_track_aligned_to_video(window, qapp, demo_media, monkeypatch):
    import vertcut.ui.main_window as mw

    p = Project(name="Извлечение на отдельную дорожку")
    add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий")
    v2 = add_video(p, str(demo_media["green"].resolve()), 1.5, "Зелёный")
    window.project = p
    window.selected_id = v2.id
    window._refresh_all()
    fake = type("FakeExtract", (_FakeExtractDialog,), {"mode": "add", "mute": True, "last_args": None})
    monkeypatch.setattr(mw, "ExtractAudioDialog", fake)
    monkeypatch.setattr(window, "_execute_task", _synchronous_task_runner())
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *a, **k: None)
    window._extract_audio_from_selected()
    qapp.processEvents()
    assert fake.last_args[1] == pytest.approx(2.0)
    clips = window.project.audio_clips
    assert len(clips) == 1
    extracted = clips[0]
    assert "— звук" in extracted.title and extracted.kind == "voice"
    assert extracted.track == 0 and extracted.start == pytest.approx(2.0)
    assert window.project.audio_duration == pytest.approx(3.5)
    assert window.project.start_of(extracted.id) == pytest.approx(2.0)
    assert window.project.video_clips[1].mute_source_audio is True
    # В таймлайне теперь две видеодорожки (V1) и отдельная звуковая A1.
    assert len(window.project.audio_lanes()) == 1
    assert window.selected_id == extracted.id
    window._undo()
    assert len(window.project.audio_clips) == 0
    assert window.project.video_clips[1].mute_source_audio is False


def test_extract_audio_overlaps_existing_sounds_on_new_lane(window, qapp, demo_media, monkeypatch):
    import vertcut.ui.main_window as mw

    p = Project(name="Извлечение поверх музыки")
    add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий")
    v2 = add_video(p, str(demo_media["green"].resolve()), 1.5, "Зелёный")
    add_audio(p, str(demo_media["voice"].resolve()), 2.0, kind="voice", title="Голос", track=0, start=0.0)
    add_audio(p, str(demo_media["music"].resolve()), 2.0, kind="music", title="Музыка", track=1, start=0.0)
    window.project = p
    window.selected_id = v2.id
    window._refresh_all()
    fake = type("FakeExtract", (_FakeExtractDialog,), {"mode": "add", "mute": True, "last_args": None})
    monkeypatch.setattr(mw, "ExtractAudioDialog", fake)
    monkeypatch.setattr(window, "_execute_task", _synchronous_task_runner())
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *a, **k: None)
    window._extract_audio_from_selected()
    qapp.processEvents()
    assert fake.last_args[1:3] == pytest.approx((2.0, 2.0))
    clips = window.project.audio_clips
    assert len(clips) == 3 and clips[0].title == "Голос" and clips[1].title == "Музыка"
    extracted = clips[2]
    # Даже при уже занятом времени звук встаёт на новую дорожку A3 синхронно видео.
    assert extracted.track == 2
    assert window.project.start_of(extracted.id) == pytest.approx(2.0)
    assert window.project.audio_duration == pytest.approx(3.5)
    assert window.project.audio_track_count == 3
    assert window.project.video_clips[1].mute_source_audio is True


def test_extract_audio_save_to_wav_does_not_change_project(window, qapp, demo_media, tmp_path, monkeypatch):
    import vertcut.ui.main_window as mw
    from PySide6.QtWidgets import QFileDialog

    p = Project(name="Сохранение WAV")
    v1 = add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий")
    window.project = p
    window.selected_id = v1.id
    window._refresh_all()
    target = tmp_path / "extracted_sound.wav"
    fake = type("FakeExtract", (_FakeExtractDialog,), {"mode": "save", "mute": False, "last_args": None})
    monkeypatch.setattr(mw, "ExtractAudioDialog", fake)
    monkeypatch.setattr(window, "_execute_task", _synchronous_task_runner())
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    messages = []
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *a, **k: messages.append(a))
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *a, **k: messages.append(("warning", a)))
    window._extract_audio_from_selected()
    qapp.processEvents()
    assert target.exists() and target.stat().st_size > 1000
    assert len(window.project.audio_clips) == 0
    assert window.project.video_clips[0].mute_source_audio is False
    assert len(window.undo_stack) == 0
    assert messages and messages[0][1] == "Звук сохранён"


def test_add_video_music_and_voice_buttons_open_dialogs_without_errors(window, qapp, demo_media, monkeypatch):
    """Регрессия: клики «+ Видео», «Музыка», «Озвучка» не должны падать из-за пути диалога."""
    import sys
    from PySide6.QtWidgets import QFileDialog

    calls: list[tuple[str, str]] = []
    source_by_title = {
        "Добавить видео": str(demo_media["blue"]),
        "Добавить музыку": str(demo_media["music"]),
        "Добавить озвучку": str(demo_media["voice"]),
    }

    def fake_open(parent, title, start, filters):
        calls.append((title, str(start)))
        assert start and Path(start).is_dir(), f"Стартовая папка диалога не существует: {start}"
        return ([source_by_title[title]], "")

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(fake_open))
    errors: list[BaseException] = []
    old_hook = sys.excepthook
    sys.excepthook = lambda typ, val, tb: errors.append(val)
    try:
        window.add_video_btn.click()
        qapp.processEvents()
        window.add_music_btn.click()
        qapp.processEvents()
        window.add_voice_btn.click()
        qapp.processEvents()
    finally:
        sys.excepthook = old_hook
    assert not errors, f"Ошибка в обработчике кнопки: {errors[0]!r}"
    assert [c[0] for c in calls] == ["Добавить видео", "Добавить музыку", "Добавить озвучку"]
    assert all(Path(start).is_dir() for _, start in calls)
    p = window.project
    assert len(p.video_clips) == 1
    assert len(p.audio_clips) == 2
    assert p.audio_clips[0].kind == "music"
    assert p.audio_clips[0].captions_enabled is False
    assert p.audio_clips[1].kind == "voice"
    assert p.audio_clips[1].captions_enabled is True
    assert window.dirty
    assert len(window.undo_stack) == 3


def test_export_dialog_uses_existing_default_folder(window, qapp, demo_media, tmp_path, monkeypatch):
    add_demo(window, demo_media)
    window.project.path = ""
    captured: list[str] = []
    target = tmp_path / "export_from_dialog.mp4"

    def fake_save(parent, title, default, filters):
        captured.append(default)
        return (str(target), "")

    monkeypatch.setattr("vertcut.ui.main_window.QFileDialog.getSaveFileName", staticmethod(fake_save))
    exported: list[str] = []
    monkeypatch.setattr(window, "_export_to_file", lambda path, announce=True: exported.append(path) or True)
    window._export_dialog()
    assert captured and Path(captured[0]).parent.is_dir()
    assert captured[0].lower().endswith(".mp4")
    assert exported == [str(target)]


def test_add_video_button_first_v1_next_always_overlay_and_layer_controls_apply(window, qapp, demo_media, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    assert not hasattr(window, "overlay_video_btn"), "Отдельной кнопки «Наложить видео поверх» быть не должно"
    calls: list[tuple[str, str]] = []
    queue = [str(demo_media["blue"]), str(demo_media["green"]), str(demo_media["long"])]

    def fake_open(parent, title, start, filters):
        calls.append((title, str(start)))
        return ([queue.pop(0)], "")

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(fake_open))
    window.current_time = 0.0
    window.add_video_btn.click()
    qapp.processEvents()
    p = window.project
    assert calls and calls[0][0] == "Добавить видео" and Path(calls[0][1]).is_dir()
    assert p.video_track_count == 1
    first = p.video_clips[0]
    assert first.track == 0 and first.start == pytest.approx(0.0) and first.scale == pytest.approx(1.0)
    assert window.selected_id == first.id
    assert window.video_layer_start_spin.isEnabled()  # «Начало» доступно и для V1

    # Второе видео через обычную кнопку «+ Видео» сразу ложится поверх на V2.
    window.current_time = 0.25
    window.add_video_btn.click()
    qapp.processEvents()
    assert p.video_track_count == 2
    second = next(c for c in p.video_clips if c.id != first.id)
    assert second.track == 1 and second.start == pytest.approx(0.25)
    assert second.scale == pytest.approx(0.45) and second.x == pytest.approx(0.72) and second.y == pytest.approx(0.28)
    assert second.mute_source_audio is True

    # Третье — на следующей дорожке V3; длинный файл обрезается по основе и встаёт с её начала.
    window.current_time = 0.25
    window.add_video_btn.click()
    qapp.processEvents()
    assert len(calls) == 3 and p.video_track_count == 3
    third = next(c for c in p.video_clips if c.track == 2)
    assert window.selected_id == third.id
    assert third.start == pytest.approx(0.0) and third.duration == pytest.approx(2.0)
    assert third.scale == pytest.approx(0.45) and third.mute_source_audio is True
    assert [l["kind"] for l in window.timeline.canvas._lanes()] == ["video", "video", "video", "audio"]
    assert window.video_scale_spin.isEnabled() and window.video_scale_spin.value() == pytest.approx(45.0)
    assert window.video_layer_start_spin.value() == pytest.approx(0.0)
    assert window.inspector_scroll.horizontalScrollBar().maximum() == 0, "Свойства не должны обрезаться по горизонтали"

    window.video_layer_start_spin.setValue(0.4)
    window.video_scale_spin.setValue(60.0)
    window.video_pos_x_spin.setValue(30.0)
    window.video_pos_y_spin.setValue(40.0)
    undo_before = len(window.undo_stack)
    window.video_layer_apply_btn.click()
    qapp.processEvents()
    third = next(c for c in window.project.video_clips if c.id == third.id)
    assert third.start == pytest.approx(0.4)
    assert third.scale == pytest.approx(0.6)
    assert third.x == pytest.approx(0.3) and third.y == pytest.approx(0.4)
    assert len(window.undo_stack) == undo_before + 1
    window._undo()
    third = next(c for c in window.project.video_clips if c.id == third.id)
    assert third.start == pytest.approx(0.0) and third.scale == pytest.approx(0.45)
    assert third.x == pytest.approx(0.72) and third.y == pytest.approx(0.28)


def test_new_sounds_get_own_audio_tracks_and_can_start_at_different_times(window, qapp, demo_media):
    add_demo(window, demo_media)  # озвучка на A1
    assert window.project.audio_track_count == 1
    window._add_audio_files([str(demo_media["music"])], "music")
    qapp.processEvents()
    p = window.project
    assert p.audio_track_count == 2
    music = next(c for c in p.audio_clips if c.kind == "music")
    voice = next(c for c in p.audio_clips if c.kind == "voice")
    assert music.track == 1 and voice.track == 0
    assert music.start == pytest.approx(0.0) and voice.start == pytest.approx(0.0)
    assert p.audio_duration == pytest.approx(2.0)  # оба звука играют параллельно
    assert window.selected_id == music.id
    window.audio_start_spin.setValue(0.75)
    undo_before = len(window.undo_stack)
    window.audio_start_apply_btn.click()
    qapp.processEvents()
    music = next(c for c in window.project.audio_clips if c.id == music.id)
    assert music.start == pytest.approx(0.75)
    assert window.project.audio_duration == pytest.approx(2.75)
    assert len(window.undo_stack) == undo_before + 1
    window._undo()
    music = next(c for c in window.project.audio_clips if c.id == music.id)
    assert music.start == pytest.approx(0.0)


def test_preview_proxy_shows_overlay_video_at_its_position_and_time(window, qapp, demo_media):
    p = Project(name="PiP превью")
    add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий фон")
    ov = add_video(
        p, str(demo_media["green"].resolve()), 1.5, "Зелёный поверх",
        track=1, start=0.5, scale=0.5, x=0.25, y=0.25, mute_source_audio=True,
    )
    window.project = p
    window.selected_id = ov.id
    window.current_time = 0.2
    window._refresh_all()
    fp = window._current_proxy_fp()
    assert wait_until(qapp, lambda: window._proxy_ready_fp == fp and window._proxy_loaded_fp == fp, 15.0)
    assert wait_until(qapp, lambda: window.preview._frame is not None, 4.0)

    def pixel(x: int, y: int):
        image = window.preview._frame
        assert image is not None and not image.isNull()
        return image.pixelColor(x, y)

    window._seek_to(0.2)
    assert wait_until(qapp, lambda: (c := pixel(90, 160)).blue() > c.red(), 5.0, step=20)
    c = pixel(90, 160)  # до начала наложения в (90,160) — синий фон
    assert c.blue() > c.red()
    window._seek_to(1.0)
    ok = wait_until(qapp, lambda: (c := pixel(90, 160)).green() > c.blue(), 5.0, step=20)
    assert ok, (
        "Пиксель (90,160) после seek(1.0):", pixel(90, 160).getRgb(),
        "time", round(window.current_time, 3), "still_source", window._still_source,
        "gen", window._latest_proxy_frame_gen, "proxy", window._proxy_ready_path,
        "frame", window.preview._frame.size().toTuple() if window.preview._frame is not None else None,
    )
    c = pixel(90, 160)  # внутри PiP (центр 25%/25%, ширина 50%) — зелёный
    assert c.green() > c.blue() and c.green() > c.red()
    c2 = pixel(300, 560)  # вне PiP — синий фон
    assert c2.blue() > c2.red()


def test_timeline_scrolled_clip_is_masked_under_lane_labels(window, qapp, demo_media):
    """Клип, уехавший под колонку подписей, не должен рисоваться поверх V1/ВИДЕО."""
    add_demo(window, demo_media)
    window.timeline.fit_to_width()
    pump(qapp, 60)
    canvas = window.timeline.canvas
    canvas.set_zoom(90.0, 86.0)
    canvas.apply_scroll(150)
    canvas.refresh()
    qapp.processEvents()
    pump(qapp, 40)
    image = canvas.grab().toImage()
    y = int(canvas.lane_y("video", 0) + 66)
    gutter = image.pixelColor(40, y)
    assert gutter.blue() < 100 and gutter.red() < 100 and gutter.green() < 100, (
        "В левой колонке виден фрагмент клипа вместо фона с подписью",
        gutter.getRgb(),
    )
    inside = image.pixelColor(86 + 35, y)
    assert inside.blue() > 120, ("Справа от колонки клип должен оставаться видимым", inside.getRgb())
    # Текст клипа «прилип» к видимой части: у правой границы колонки есть контрастные
    # пиксели подписи (бейдж/заголовок), а не только однотонный градиент.
    strip = [image.pixelColor(x, int(canvas.lane_y("video", 0) + 50)) for x in range(88, 180)]
    assert max(c.lightness() for c in strip) - min(c.lightness() for c in strip) > 35


def test_preview_drag_moves_and_resizes_v1_and_undo_restores(window, qapp, demo_media):
    p = Project(name="V1 на превью")
    v = add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий фон")
    window.project = p
    window.selected_id = v.id
    window.current_time = 1.0
    window._refresh_all()
    pump(qapp, 80)
    assert window.preview.selected_video_id == v.id
    assert window.video_scale_spin.isEnabled() and window.video_pos_x_spin.isEnabled()
    assert window.video_layer_apply_btn.isEnabled() and window.video_layer_start_spin.isEnabled()
    assert window.inspector_scroll.horizontalScrollBar().maximum() == 0
    frame = window.preview.video_rect()
    geometry = window.preview.video_geometry(v.id)
    assert geometry is not None
    clip, box, handles = geometry
    assert box.width() == pytest.approx(frame.width(), abs=1.2)
    assert box.height() == pytest.approx(frame.height(), abs=1.2)
    sx = frame.center().x()
    sy = frame.top() + frame.height() * 0.35
    undo_before = len(window.undo_stack)
    window.preview.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, window.preview, sx, sy))
    assert window.preview._video_drag_mode == "move"
    window.preview.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, window.preview,
        sx + frame.width() * 0.1, sy + frame.height() * 0.08,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    window.preview.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, window.preview,
        sx + frame.width() * 0.1, sy + frame.height() * 0.08,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    moved = window.project.find(v.id)[2]
    assert moved.x == pytest.approx(0.6, abs=0.01)
    assert moved.y == pytest.approx(0.58, abs=0.01)
    assert moved.scale == pytest.approx(1.0, abs=0.001)
    assert window.preview._video_drag_mode == ""
    assert len(window.undo_stack) == undo_before + 1 and window.dirty

    # Угловая ручка уменьшает V1; центр остаётся на месте.
    window._on_timeline_selection(moved.id)
    pump(qapp, 30)
    geometry = window.preview.video_geometry(moved.id)
    clip, box, handles = geometry
    handle = handles["br"]
    center = box.center()
    window.preview.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, window.preview, handle.x(), handle.y()))
    assert window.preview._video_drag_mode == "resize"
    tx = center.x() + (handle.x() - center.x()) * 0.5
    ty = center.y() + (handle.y() - center.y()) * 0.5
    window.preview.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, window.preview, tx, ty,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    window.preview.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, window.preview, tx, ty,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    resized = window.project.find(v.id)[2]
    assert resized.scale == pytest.approx(0.5, abs=0.06)
    assert resized.x == pytest.approx(0.6, abs=0.02) and resized.y == pytest.approx(0.58, abs=0.02)
    window._undo()
    after_one_undo = window.project.find(v.id)[2]
    assert after_one_undo.scale == pytest.approx(1.0, abs=0.001)
    assert after_one_undo.x == pytest.approx(0.6, abs=0.02)
    window._undo()
    restored = window.project.find(v.id)[2]
    assert (restored.x, restored.y, restored.scale) == pytest.approx((0.5, 0.5, 1.0), abs=0.001)


def test_preview_click_selects_overlay_then_drags_and_resizes_it(window, qapp, demo_media):
    p = Project(name="Наложение на превью")
    add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий фон")
    ov = add_video(
        p, str(demo_media["green"].resolve()), 1.5, "Зелёный поверх",
        track=1, start=0.3, scale=0.45, x=0.72, y=0.28,
        aspect=360.0 / 640.0, mute_source_audio=True,
    )
    window.project = p
    window.selected_id = ""
    window.current_time = 0.8
    window._refresh_all()
    pump(qapp, 80)
    frame = window.preview.video_rect()
    geometry = window.preview.video_geometry(ov.id)
    assert geometry is not None
    clip, box, handles = geometry
    center = box.center()
    assert window.preview._video_at(center, frame).id == ov.id
    undo_before = len(window.undo_stack)
    # Клик по наложению на превью выбирает его и сразу позволяет перетаскивать.
    window.preview.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, window.preview, center.x(), center.y()))
    assert window.selected_id == ov.id
    assert window.preview._video_drag_mode == "move"
    window.preview.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, window.preview,
        center.x() - frame.width() * 0.1, center.y() + frame.height() * 0.05,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    window.preview.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, window.preview,
        center.x() - frame.width() * 0.1, center.y() + frame.height() * 0.05,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    moved = window.project.find(ov.id)[2]
    assert moved.x == pytest.approx(0.62, abs=0.012)
    assert moved.y == pytest.approx(0.33, abs=0.012)
    assert moved.track == 1 and moved.scale == pytest.approx(0.45, abs=0.001)
    assert window.selected_id == ov.id
    assert len(window.undo_stack) == undo_before + 1

    geometry = window.preview.video_geometry(ov.id)
    clip, box, handles = geometry
    handle = handles["br"]
    center = box.center()
    window.preview.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, window.preview, handle.x(), handle.y()))
    assert window.preview._video_drag_mode == "resize"
    tx = center.x() + (handle.x() - center.x()) * 0.6
    ty = center.y() + (handle.y() - center.y()) * 0.6
    window.preview.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, window.preview, tx, ty,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    window.preview.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, window.preview, tx, ty,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    resized = window.project.find(ov.id)[2]
    assert resized.scale == pytest.approx(0.45 * 0.6, abs=0.04)
    assert resized.x == pytest.approx(0.62, abs=0.02) and resized.y == pytest.approx(0.33, abs=0.02)
    assert window.dirty


def test_timeline_drag_moves_video_in_time_and_across_video_tracks(window, qapp, demo_media):
    p = Project(name="Свободное перетаскивание")
    v1 = add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий фон")
    ov = add_video(
        p, str(demo_media["green"].resolve()), 1.5, "Зелёный поверх",
        track=1, start=0.4, scale=0.45, x=0.72, y=0.28, mute_source_audio=True,
    )
    window.project = p
    window.current_time = 0.0
    window.selected_id = ""
    window._refresh_all()
    window.timeline.fit_to_width()
    pump(qapp, 100)
    c = window.timeline.canvas
    pps = c.px_per_sec
    undo_before = len(window.undo_stack)

    # V1: тянем тело клипа вправо на 0.5 с (не за край-триммер).
    item = c._find_layout(v1.id)
    assert item is not None
    rect = item["rect"]
    sx, sy = rect.center().x(), rect.center().y()
    c.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, c, sx, sy))
    assert c._mode == "move" and not c._move_dragging
    c.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, c, sx + 0.5 * pps, sy,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    assert c._mode == "move" and c._move_dragging
    c.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, c, sx + 0.5 * pps, sy,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    v1_after = window.project.find(v1.id)[2]
    assert v1_after.start == pytest.approx(0.5, abs=0.06) and v1_after.track == 0
    assert len(window.undo_stack) == undo_before + 1
    assert c._mode == ""
    pump(qapp, 80)

    # V2: сдвигаем на 0.2 с влево по времени.
    item = c._find_layout(ov.id)
    assert item is not None
    rect = item["rect"]
    ox, oy = rect.center().x(), rect.center().y()
    c.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, c, ox, oy))
    c.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, c, ox - 0.2 * pps, oy,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    c.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, c, ox - 0.2 * pps, oy,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    ov_after = window.project.find(ov.id)[2]
    assert ov_after.start == pytest.approx(0.2, abs=0.06) and ov_after.track == 1
    assert len(window.undo_stack) == undo_before + 2
    pump(qapp, 80)

    # V2 → V1: переносим клип мышью на другую видеодорожку.
    item = c._find_layout(ov.id)
    assert item is not None
    rect = item["rect"]
    mx, my = rect.center().x(), rect.center().y()
    target_y = c.lane_y("video", 0) + rect.height() / 2.0
    c.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, c, mx, my))
    c.mouseMoveEvent(_mouse(
        QEvent.Type.MouseMove, c, mx, target_y,
        button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton,
    ))
    c.mouseReleaseEvent(_mouse(
        QEvent.Type.MouseButtonRelease, c, mx, target_y,
        button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.NoButton,
    ))
    ov_moved = window.project.find(ov.id)[2]
    assert ov_moved.track == 0
    assert ov_moved.start == pytest.approx(0.2, abs=0.06)
    assert [l["track_index"] for l in c._lanes() if l["kind"] == "video"] == [0]
    assert len(window.undo_stack) == undo_before + 3
    pump(qapp, 80)
    window._undo()
    pump(qapp, 80)
    restored = window.project.find(ov.id)[2]
    assert restored.track == 1 and restored.start == pytest.approx(0.2, abs=0.06)


def test_preview_shrinks_v1_immediately_without_waiting_for_proxy_rebuild(window, qapp, demo_media):
    """После изменения размера видео должно сразу уменьшиться на превью, даже пока прокси не готов."""
    p = Project(name="Живой композит")
    v = add_video(p, str(demo_media["blue"].resolve()), 2.0, "Синий")
    add_video(
        p, str(demo_media["green"].resolve()), 1.5, "Зелёный поверх",
        track=1, start=0.3, scale=0.45, x=0.72, y=0.28, aspect=360.0 / 640.0,
        mute_source_audio=True,
    )
    window.project = p
    window.selected_id = v.id
    window.current_time = 1.0
    window._refresh_all()
    # Запрещаем пересборку прокси на время теста: проверяем именно мгновенный композит.
    window._proxy_timer.setInterval(600000)
    window._proxy_timer.stop()
    window.video_scale_spin.setValue(50.0)
    window.video_pos_x_spin.setValue(30.0)
    window.video_pos_y_spin.setValue(30.0)
    window.video_layer_apply_btn.click()
    qapp.processEvents()
    frame = window.preview.video_rect()

    def sample(fx: float, fy: float):
        image = window.preview.grab().toImage()
        return image.pixelColor(int(frame.left() + frame.width() * fx), int(frame.top() + frame.height() * fy))

    def shrunk_visible() -> bool:
        inside = sample(0.30, 0.30)
        overlay = sample(0.72, 0.25)
        outside = sample(0.85, 0.85)
        return (
            inside.blue() > inside.red() + 30
            and overlay.green() > overlay.blue() + 15
            and outside.blue() < 65 and outside.red() < 65
        )

    assert wait_until(qapp, shrunk_visible, 6.0, step=40), (
        "Видео не уменьшилось на превью без ожидания прокси:",
        sample(0.30, 0.30).getRgb(), sample(0.72, 0.25).getRgb(), sample(0.85, 0.85).getRgb(),
        "live", window.preview._has_live_layers(), "source", window._still_source,
    )
    assert window.preview._has_live_layers()
    assert window.preview._live_time == pytest.approx(1.0, abs=0.03)
    assert window._still_source == "live"
