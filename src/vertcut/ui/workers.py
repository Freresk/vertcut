"""Фоновые задачи и загрузчик кадров предпросмотра."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal
from PySide6.QtGui import QImage


class TaskThread(QThread):
    """Выполняет функцию в фоне; умеет передавать строковый/числовой прогресс."""

    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(object)

    def __init__(self, func, pass_progress: bool = True, parent=None):
        super().__init__(parent)
        self._func = func
        self._pass_progress = pass_progress
        self.result = None
        self.error = ""

    def _emit_progress(self, value) -> None:
        self.progress.emit(value)

    def run(self) -> None:
        try:
            if self._pass_progress:
                result = self._func(self._emit_progress)
            else:
                result = self._func()
            self.result = result
            self.succeeded.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc) or exc.__class__.__name__
            traceback.print_exc()
            self.failed.emit(self.error)


class _FrameSignals(QObject):
    done = Signal(int, object, bool)


class _FrameTask(QRunnable):
    def __init__(self, generation: int, project, time: float, width: int, height: int, signals: _FrameSignals):
        super().__init__()
        self.generation = generation
        self.project = project
        self.time = time
        self.width = width
        self.height = height
        self.signals = signals

    def run(self) -> None:
        data = None
        ok = False
        try:
            from .. import media

            data = media.render_project_frame(self.project, self.time, self.width, self.height)
            ok = bool(data)
        except Exception:  # noqa: BLE001
            ok = False
            data = None
        self.signals.done.emit(self.generation, data, ok)


class FrameLoader(QObject):
    """Однопоточная очередь запросов кадра: во время перетаскивания важен только последний."""

    loaded = Signal(int, object)  # generation, QImage | None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._signals = _FrameSignals(self)
        self._signals.done.connect(self._on_done)
        self._busy = False
        self._pending: tuple[int, object, float, int, int] | None = None
        self._generation = 0

    def request(self, project, time: float, width: int = 360, height: int = 640) -> int:
        self._generation += 1
        gen = self._generation
        snapshot = project.clone()
        self._pending = (gen, snapshot, float(time), int(width), int(height))
        if not self._busy:
            self._start_pending()
        return gen

    def _start_pending(self) -> None:
        if self._pending is None:
            return
        gen, snapshot, time, width, height = self._pending
        self._pending = None
        self._busy = True
        self.pool.start(_FrameTask(gen, snapshot, time, width, height, self._signals))

    def _on_done(self, generation: int, data, ok: bool) -> None:
        self._busy = False
        if ok and data:
            image = QImage()
            if image.loadFromData(data):
                self.loaded.emit(generation, image)
        if self._pending is not None:
            self._start_pending()

    def cancel_pending(self) -> None:
        self._pending = None
        self._generation += 1
