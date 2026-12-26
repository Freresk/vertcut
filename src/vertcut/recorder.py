"""Запись голоса с микрофона в WAV через QtMultimedia (``QAudioSource``).

Модуль не зависит от QtWidgets: достаточно ``QCoreApplication`` (в приложении —
``QApplication``). Звук пишется в WAV 16 бит PCM, моно, 44100 Гц.

Как пользоваться из главного окна::

    recorder = AudioRecorder(self)
    recorder.level_changed.connect(self._on_level)
    recorder.error.connect(self._on_record_error)    # текст на русском
    recorder.finished.connect(self._on_record_finished)  # путь к WAV
    recorder.start(str(path))                        # True — запись пошла
    ...
    path = recorder.stop()                           # str | None

Пока идёт запись, раз в 50 мс читаются все доступные байты
(``QAudioSource.bytesAvailable()``) в ``QIODevice``. Из каждого прочитанного
блока считается RMS-уровень для ``level_changed``; длительность доступна
через свойство ``elapsed_seconds`` и сигнал ``elapsed_changed``.

Сигналы
-------
``level_changed(float)``
    Текущий уровень громкости 0..1 (RMS с усилением ``LEVEL_GAIN``).
    Когда звук перестаёт приходить, приходит 0.0.
``elapsed_changed(float)``
    Длительность уже полученного звука в секундах (удобно для таймера).
``error(str)``
    Понятное пользователю описание проблемы (на русском языке).
``finished(str)``
    Путь сохранённого WAV. Испускается после каждого успешного сохранения:
    и при обычном ``stop()``, и при аварийной остановке устройства, если
    достаточно звука уже накоплено (тогда перед ним приходит ``error``).

Поведение ``stop()``
--------------------
* обычная запись — WAV сохраняется, возвращается путь, испускается ``finished``;
* запись короче ``MIN_DURATION_SECONDS`` — файл не создаётся, возвращается
  ``None``, причина приходит в ``error``;
* запись уже завершилась из-за ошибки устройства — возвращается ``None``
  (сохранённая часть уже пришла в ``finished``);
* запись не ведётся — ``None`` без сигналов.

``cancel()`` прекращает запись и выбрасывает накопленный звук без сигналов
``error``/``finished``. Уже сохранённые файлы он не удаляет.
"""
from __future__ import annotations

import array
import math
import os
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtMultimedia import QAudioDevice, QAudioFormat, QAudioSource, QMediaDevices

try:  # PySide6 6.12: QAudioSource возвращает QtAudio.State / QtAudio.Error
    from PySide6.QtMultimedia import QtAudio
except ImportError:  # pragma: no cover - запас для сборок, где есть только QAudio
    from PySide6.QtMultimedia import QAudio as QtAudio  # type: ignore[no-redef]

SAMPLE_RATE = 44100
CHANNELS = 1
SAMPLE_WIDTH = 2  # байт на отсчёт (16 бит)
BYTES_PER_FRAME = CHANNELS * SAMPLE_WIDTH
LEVEL_GAIN = 4.0
POLL_INTERVAL_MS = 50
BUFFER_SECONDS = 0.5
MIN_DURATION_SECONDS = 0.2

_STOPPED_UNEXPECTEDLY = (
    "Запись с микрофона неожиданно остановилась. "
    "Проверьте, что микрофон подключён и доступен."
)
_START_FAILED = (
    "Не удалось начать запись с микрофона. "
    "Проверьте, что он подключён и доступен."
)


def make_audio_format() -> QAudioFormat:
    """Формат записи VertCut: 44100 Гц, моно, 16-битный PCM (Int16)."""
    fmt = QAudioFormat()
    fmt.setSampleRate(SAMPLE_RATE)
    fmt.setChannelCount(CHANNELS)
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    return fmt


def pcm_level(pcm: bytes | bytearray | memoryview, gain: float = LEVEL_GAIN) -> float:
    """Уровень громкости PCM-блока (16 бит, little-endian) в диапазоне 0..1.

    Значение — среднеквадратичная амплитуда (RMS), делённая на полную шкалу
    (32768), умноженная на ``gain`` и ограниченная единицей. При
    ``gain=1.0`` это обычный RMS в долях полной шкалы. Нечётный «хвостовой»
    байт (неполный отсчёт) игнорируется.
    """
    raw = bytes(pcm)
    raw = raw[: len(raw) - (len(raw) % SAMPLE_WIDTH)]
    if not raw:
        return 0.0
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    total = 0
    for sample in samples:
        total += sample * sample
    rms = math.sqrt(total / len(samples)) / 32768.0
    return max(0.0, min(1.0, rms * float(gain)))


def write_wav(
    path: str | os.PathLike[str],
    pcm: bytes | bytearray | memoryview,
    *,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    sample_width: int = SAMPLE_WIDTH,
) -> str:
    """Записать сырой PCM в WAV (через :mod:`wave`) и вернуть путь строкой.

    Запись атомарная: данные сначала пишутся во временный файл рядом с целевым
    и только потом подменяют его через :func:`os.replace`. Поэтому при ошибке
    (нет места, нет прав) целевой файл не остаётся «полузаписанным», а
    временный удаляется. Неполный последний отсчёт отбрасывается.
    """
    target = Path(os.fspath(path)).expanduser()
    frame_size = int(channels) * int(sample_width)
    raw = bytes(pcm)
    if frame_size > 0 and len(raw) % frame_size:
        raw = raw[: len(raw) - len(raw) % frame_size]
    fd, tmp_name = tempfile.mkstemp(
        prefix=".vertcut-rec-", suffix=".wav.part", dir=str(target.parent)
    )
    os.close(fd)
    try:
        with wave.open(tmp_name, "wb") as wav_file:
            wav_file.setnchannels(int(channels))
            wav_file.setsampwidth(int(sample_width))
            wav_file.setframerate(int(sample_rate))
            wav_file.writeframes(raw)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return str(target)


def _describe_audio_error(error: Any) -> str:
    """Понятный русский текст для QtAudio.Error."""
    if error == QtAudio.Error.NoError:
        return ""
    if error == QtAudio.Error.OpenError:
        return (
            "Не удалось получить доступ к микрофону. Проверьте, что он подключён, "
            "не занят другим приложением и разрешён для приложений в настройках Windows."
        )
    if error == QtAudio.Error.IOError:
        return (
            "Ошибка ввода-вывода при записи с микрофона. "
            "Проверьте подключение устройства и попробуйте снова."
        )
    if error == QtAudio.Error.UnderrunError:
        return (
            "Буфер записи переполнен: компьютер не успевает обрабатывать звук "
            "с микрофона. Закройте лишние программы и попробуйте снова."
        )
    if error == QtAudio.Error.FatalError:
        return (
            "Критическая ошибка устройства записи. "
            "Переподключите микрофон и попробуйте снова."
        )
    return "Не удалось записать звук с микрофона: ошибка устройства."


def _device_is_null(device: Any) -> bool:
    try:
        return bool(device.isNull())
    except (AttributeError, RuntimeError):
        return False


def _device_description(device: Any) -> str:
    try:
        name = device.description()
    except (AttributeError, RuntimeError):
        name = ""
    return str(name) if name else "Микрофон"


def _default_input() -> QAudioDevice | None:
    """Микрофон по умолчанию (или первый доступный), иначе None."""
    device: Any = None
    try:
        device = QMediaDevices.defaultAudioInput()
    except Exception:  # оборудование/плагин недоступны — не роняем приложение
        device = None
    if device is not None and not _device_is_null(device):
        return device
    try:
        for candidate in QMediaDevices.audioInputs():
            if not _device_is_null(candidate):
                return candidate
    except Exception:
        pass
    return None


def _create_source(device: QAudioDevice, fmt: QAudioFormat, parent: QObject) -> QAudioSource:
    """Создать QAudioSource (вынесено отдельно, чтобы тесты подменяли оборудование)."""
    return QAudioSource(device, fmt, parent)


def _release_source(source: Any, slot: Any) -> None:
    """Аккуратно отключить и остановить QAudioSource, не роняя приложение."""
    try:
        source.stateChanged.disconnect(slot)
    except (RuntimeError, TypeError, AttributeError):
        pass
    try:
        source.stop()
    except (RuntimeError, AttributeError):
        pass
    try:
        source.deleteLater()
    except (RuntimeError, AttributeError):
        pass


class AudioRecorder(QObject):
    """Запись с микрофона в WAV 16 бит PCM, моно, 44100 Гц.

    Конструктор понимает как ``AudioRecorder(parent)``, так и
    ``AudioRecorder(path)`` / ``AudioRecorder(path=...)``. Явный путь в
    ``start(path)`` важнее пути из конструктора и действует только на эту
    запись. ``device`` позволяет заранее выбрать QAudioDevice; по умолчанию
    при каждом старте берётся микрофон по умолчанию (с запасным вариантом —
    первым доступным устройством ввода).
    """

    level_changed = Signal(float)
    elapsed_changed = Signal(float)
    error = Signal(str)
    finished = Signal(str)

    def __init__(
        self,
        parent: QObject | str | os.PathLike[str] | None = None,
        *,
        path: str | os.PathLike[str] | None = None,
        device: QAudioDevice | None = None,
    ) -> None:
        if isinstance(parent, (str, os.PathLike)):
            if path is not None:
                raise TypeError("Путь к файлу записи указан дважды.")
            path, parent = parent, None
        super().__init__(parent)
        self._configured_path: str | None = os.fsdecode(path) if path is not None else None
        self._device: QAudioDevice | None = device
        self._source: Any = None
        self._io: Any = None
        self._pcm = bytearray()
        self._recording = False
        self._target_path: Path | None = None
        self._elapsed = 0.0
        self._last_level = 0.0
        self._last_error = ""
        self._result_path: str | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._poll)

    # ------------------------------------------------------------------ свойства

    @property
    def is_recording(self) -> bool:
        """Идёт ли запись прямо сейчас."""
        return self._recording

    @property
    def elapsed_seconds(self) -> float:
        """Длительность уже полученного звука в секундах.

        Во время записи растёт по мере поступления данных; после ``stop()``
        (в том числе неудачного) хранит последнее значение; ``cancel()`` и
        новый ``start()`` сбрасывают его в 0.
        """
        return self._elapsed

    @property
    def output_path(self) -> str | None:
        """Путь текущей/последней записи, иначе путь из конструктора."""
        if self._target_path is not None:
            return str(self._target_path)
        return self._configured_path

    @property
    def last_error(self) -> str:
        """Текст последней ошибки (пустая строка, если ошибок не было)."""
        return self._last_error

    def device_name(self) -> str:
        """Название выбранного/микрофона по умолчанию; пустая строка, если его нет."""
        device: Any = self._device
        if device is None:
            device = _default_input()
        if device is None:
            return ""
        try:
            name = device.description()
        except (AttributeError, RuntimeError):
            return ""
        return str(name or "")

    # ------------------------------------------------------------- публичный API

    def start(self, path: str | os.PathLike[str] | None = None) -> bool:
        """Начать запись в ``path`` (или в путь из конструктора).

        Возвращает True, если запись действительно началась. При любой
        проблеме (нет пути, нет микрофона, нет доступа, формат не поддержан)
        возвращает False и испускает ``error`` с русским текстом; исключения
        наружу не выбрасываются.
        """
        if self._recording:
            self._report_error("Запись уже идёт. Сначала остановите или отмените текущую запись.")
            return False

        target = self._prepare_target(path)
        if target is None:
            return False

        device = self._device if self._device is not None else _default_input()
        if device is None or _device_is_null(device):
            self._report_error("Микрофон не найден. Подключите микрофон и попробуйте снова.")
            return False

        fmt = make_audio_format()
        try:
            supported = bool(device.isFormatSupported(fmt))
        except Exception:
            supported = False
        if not supported:
            self._report_error(
                f"Микрофон «{_device_description(device)}» не поддерживает запись "
                "в формате WAV 16 бит, моно, 44100 Гц."
            )
            return False

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._report_error(f"Не удалось создать папку для записи «{target.parent}»: {exc}")
            return False

        source: Any = None
        try:
            source = _create_source(device, fmt, self)
            source.setBufferFrameCount(max(1, int(SAMPLE_RATE * BUFFER_SECONDS)))
            source.stateChanged.connect(self._on_source_state_changed)
            io = source.start()
        except Exception as exc:  # драйвер/плагин может бросить что угодно
            if source is not None:
                _release_source(source, self._on_source_state_changed)
            self._report_error(f"Не удалось начать запись с микрофона: {exc}")
            return False

        try:
            error = source.error()
            state = source.state()
        except Exception as exc:
            _release_source(source, self._on_source_state_changed)
            self._report_error(f"Не удалось начать запись с микрофона: {exc}")
            return False
        if io is None or error != QtAudio.Error.NoError or state == QtAudio.State.StoppedState:
            _release_source(source, self._on_source_state_changed)
            if error != QtAudio.Error.NoError:
                self._report_error(_describe_audio_error(error))
            else:
                self._report_error(_START_FAILED)
            return False

        self._pcm = bytearray()
        self._elapsed = 0.0
        self._last_level = 0.0
        self._target_path = target
        self._device = device
        self._source = source
        self._io = io
        self._result_path = None
        self._last_error = ""
        self._recording = True
        self._timer.start()
        self.elapsed_changed.emit(0.0)
        return True

    def stop(self) -> str | None:
        """Остановить запись и сохранить WAV.

        Возвращает путь сохранённого файла или None (слишком короткая запись,
        запись не началась/не ведётся, ошибка сохранения). Причина отказа
        приходит в ``error``. Если запись уже была прервана ошибкой
        устройства, возвращает None — путь сохранённой части уже пришёл
        в ``finished``.
        """
        if not self._recording:
            return None
        return self._finish()

    def cancel(self) -> None:
        """Прекратить запись, выбросив накопленные данные (без сигналов)."""
        was_recording = self._recording
        had_level = self._last_level != 0.0
        self._recording = False
        self._timer.stop()
        self._teardown_source()
        self._pcm = bytearray()
        self._elapsed = 0.0
        self._result_path = None
        self._last_error = ""
        self._target_path = None
        if was_recording or had_level:
            self._emit_level(0.0)
            self.elapsed_changed.emit(0.0)

    # ----------------------------------------------------------------- внутренности

    def _prepare_target(self, path: str | os.PathLike[str] | None) -> Path | None:
        raw: Any = path if path is not None else self._configured_path
        if raw is None:
            self._report_error("Не указан путь для сохранения записи.")
            return None
        try:
            text = os.fsdecode(raw)
        except TypeError:
            self._report_error("Не указан путь для сохранения записи.")
            return None
        if not text.strip():
            self._report_error("Не указан путь для сохранения записи.")
            return None
        target = Path(text).expanduser()
        if target.exists() and target.is_dir():
            self._report_error(f"Нельзя сохранить запись: путь «{target}» указывает на папку.")
            return None
        return target

    def _duration(self) -> float:
        return (len(self._pcm) // BYTES_PER_FRAME) / float(SAMPLE_RATE)

    def _append(self, data: bytes) -> None:
        if not data:
            return
        self._pcm.extend(data)
        self._elapsed = self._duration()

    def _report_error(self, message: str) -> None:
        self._last_error = message
        self.error.emit(message)

    def _emit_level(self, value: float) -> None:
        level = max(0.0, min(1.0, float(value)))
        self._last_level = level
        self.level_changed.emit(level)

    def _read_available(self) -> bytes:
        """Забрать всё, что QAudioSource уже накопил в буфере."""
        source, io = self._source, self._io
        if source is None or io is None:
            return b""
        try:
            available = int(source.bytesAvailable())
        except (AttributeError, RuntimeError):
            try:
                available = int(io.bytesAvailable())
            except (AttributeError, RuntimeError):
                return b""
        if available <= 0:
            return b""
        try:
            data = io.read(available)
        except RuntimeError:
            return b""
        if not data:
            return b""
        try:
            return bytes(data)
        except TypeError:
            return b""

    def _poll(self) -> None:
        """Таймер: прочитать доступные байты, обновить уровень и проверить ошибки."""
        if not self._recording:
            return
        source = self._source
        if source is None or self._io is None:
            return
        try:
            error = source.error()
        except RuntimeError:
            error = QtAudio.Error.NoError
        if error != QtAudio.Error.NoError:
            self._finish(_describe_audio_error(error))
            return

        data = self._read_available()
        if not self._recording:
            return
        if data:
            self._append(data)
            self._emit_level(pcm_level(data))
            self.elapsed_changed.emit(self._elapsed)
        else:
            self._emit_level(0.0)

        try:
            state = source.state()
        except RuntimeError:
            return
        if state == QtAudio.State.StoppedState:
            try:
                error = source.error()
            except RuntimeError:
                error = QtAudio.Error.NoError
            if error != QtAudio.Error.NoError:
                self._finish(_describe_audio_error(error))
            else:
                self._finish(_STOPPED_UNEXPECTEDLY)

    def _on_source_state_changed(self) -> None:
        """Реакция на ``QAudioSource.stateChanged``.

        Слот намеренно без параметров: в PySide6 6.12 сигнал объявлен с
        ``QAudio::State``, а реально присылает значения ``QtAudio.State``,
        которые не конвертируются в параметр слота (Qt ловит TypeError).
        Поэтому состояние и ошибку читаем из источника сами.
        """
        if not self._recording or self._source is None:
            return
        try:
            state = self._source.state()
            error = self._source.error()
        except RuntimeError:
            return
        if state != QtAudio.State.StoppedState:
            return
        if error != QtAudio.Error.NoError:
            self._finish(_describe_audio_error(error))
        else:
            self._finish(_STOPPED_UNEXPECTEDLY)

    def _finish(self, problem: str | None = None) -> str | None:
        """Остановить захват, сохранить накопленный звук (или отбросить короткий)."""
        source = self._source
        data = self._read_available()
        if data:
            self._append(data)
        if problem is None and source is not None:
            try:
                error = source.error()
                state = source.state()
            except RuntimeError:
                error, state = QtAudio.Error.NoError, None
            if error != QtAudio.Error.NoError:
                problem = _describe_audio_error(error)
            elif state == QtAudio.State.StoppedState:
                problem = _STOPPED_UNEXPECTEDLY

        self._recording = False
        self._timer.stop()
        self._teardown_source()

        duration = self._duration()
        self._elapsed = duration
        if duration < MIN_DURATION_SECONDS:
            self._pcm = bytearray()
            self._emit_level(0.0)
            self.elapsed_changed.emit(duration)
            short = (
                f"Запись слишком короткая ({duration:.2f} с) — она не сохранена. "
                f"Говорите не меньше {MIN_DURATION_SECONDS:.1f} с."
            )
            self._report_error(f"{problem} {short}" if problem else short)
            return None

        target = self._target_path
        if target is None:
            self._pcm = bytearray()
            self._emit_level(0.0)
            self._report_error("Не указан путь для сохранения записи.")
            return None
        try:
            saved = write_wav(target, self._pcm)
        except (OSError, wave.Error) as exc:
            self._pcm = bytearray()
            self._emit_level(0.0)
            if problem:
                self._report_error(problem)
            self._report_error(f"Не удалось сохранить запись в файл «{target}»: {exc}")
            return None

        self._pcm = bytearray()
        self._result_path = saved
        self._emit_level(0.0)
        self.elapsed_changed.emit(duration)
        if problem:
            self._report_error(problem)
        self.finished.emit(saved)
        return saved

    def _teardown_source(self) -> None:
        source = self._source
        self._source = None
        self._io = None
        if source is not None:
            _release_source(source, self._on_source_state_changed)
