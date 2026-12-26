"""Тесты записи голоса (``vertcut.recorder``).

Запуск из папки ``vertcut``::

    ..\\.python313\\python.exe -m pytest tests/test_recorder.py -q

или из корня рабочей папки::

    .\\.python313\\python.exe -m pytest vertcut\\tests\\test_recorder.py -q

Модуль выставляет ``QT_QPA_PLATFORM=offscreen`` до импорта PySide6, поэтому
тесты работают без рабочего стола и без ``QApplication`` — достаточно
``QCoreApplication``. Реальный микрофон нужен только интеграционному тесту:
если устройства нет, формат не поддержан или нет доступа, тест помечается
``skip`` с понятной причиной. Вся логика записи, ошибок и сохранения WAV
дополнительно проверяется на детерминированной подмене ``QAudioSource``.
"""
from __future__ import annotations

import array
import math
import os
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from PySide6.QtCore import QEventLoop, QObject, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtMultimedia import QAudioFormat, QtAudio  # noqa: E402

from vertcut import recorder as recorder_mod  # noqa: E402
from vertcut.recorder import (  # noqa: E402
    BYTES_PER_FRAME,
    MIN_DURATION_SECONDS,
    SAMPLE_RATE,
    AudioRecorder,
    make_audio_format,
    pcm_level,
    write_wav,
)


# --------------------------------------------------------------------------- фикстуры и утилиты


@pytest.fixture(scope="session")
def qt_app():
    """Один QApplication (offscreen) на сессию — его же переиспользуют UI-тесты."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _spin(ms: int) -> None:
    """Прокрутить цикл событий Qt указанное время (для реальной записи)."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _sine_pcm(
    seconds: float,
    *,
    freq: float = 440.0,
    amplitude: float = 0.25,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    """Синтетический PCM 16 бит, моно: синус с заданной амплитудой (0..1)."""
    count = int(round(seconds * sample_rate))
    samples = array.array(
        "h",
        (
            int(round(amplitude * 32767 * math.sin(2 * math.pi * freq * i / sample_rate)))
            for i in range(count)
        ),
    )
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class _FakeSignal:
    def __init__(self) -> None:
        self.slots: list[Any] = []

    def connect(self, slot: Any) -> None:
        self.slots.append(slot)

    def disconnect(self, slot: Any = None) -> None:
        if slot is None:
            self.slots.clear()
            return
        try:
            self.slots.remove(slot)
        except ValueError:
            pass

    def emit(self, *args: Any) -> None:
        for slot in list(self.slots):
            slot(*args)


class _FakeIO:
    def __init__(self, source: "_FakeSource") -> None:
        self._source = source

    def read(self, size: int) -> bytes:
        size = max(0, int(size))
        data = bytes(self._source.pending[:size])
        del self._source.pending[:size]
        return data

    def bytesAvailable(self) -> int:
        return len(self._source.pending)


class _FakeSource:
    """Детерминированная подмена QAudioSource.

    Данные «приходят» через ``feed()``, ошибка устройства — через ``fail()``;
    ``start()`` можно заставить вернуть None с заданным кодом ошибки.
    """

    def __init__(
        self,
        *,
        io_ok: bool = True,
        start_error: QtAudio.Error = QtAudio.Error.NoError,
    ) -> None:
        self.stateChanged = _FakeSignal()
        self.pending = bytearray()
        self.io = _FakeIO(self)
        self.io_ok = io_ok
        self.start_error = start_error
        self._state = QtAudio.State.StoppedState
        self._error = QtAudio.Error.NoError
        self.buffer_frame_count: int | None = None
        self.start_calls = 0
        self.stop_calls = 0
        self.delete_later_calls = 0

    def setBufferFrameCount(self, frames: int) -> None:
        self.buffer_frame_count = int(frames)

    def start(self) -> _FakeIO | None:
        self.start_calls += 1
        if not self.io_ok:
            self._error = self.start_error
            self._state = QtAudio.State.StoppedState
            return None
        self._state = QtAudio.State.ActiveState
        self._error = QtAudio.Error.NoError
        return self.io

    def state(self) -> QtAudio.State:
        return self._state

    def error(self) -> QtAudio.Error:
        return self._error

    def bytesAvailable(self) -> int:
        return len(self.pending)

    def stop(self) -> None:
        self.stop_calls += 1
        self._state = QtAudio.State.StoppedState
        # Как и настоящий сигнал Qt, зовём слот без аргументов: recorder
        # читает состояние/ошибку из самого источника.
        self.stateChanged.emit()

    def deleteLater(self) -> None:
        self.delete_later_calls += 1

    def feed(self, data: bytes) -> None:
        self.pending.extend(data)

    def fail(self, error: QtAudio.Error, state: QtAudio.State | None = None) -> None:
        self._error = error
        self._state = QtAudio.State.StoppedState if state is None else state


class _FakeDevice:
    def __init__(self, name: str = "Тестовый микрофон", *, supported: bool = True, is_null: bool = False) -> None:
        self._name = name
        self._supported = supported
        self._is_null = is_null

    def isNull(self) -> bool:
        return self._is_null

    def description(self) -> str:
        return self._name

    def isFormatSupported(self, fmt: Any) -> bool:
        return self._supported


def _install_fake(monkeypatch: pytest.MonkeyPatch, fake: _FakeSource) -> None:
    monkeypatch.setattr(recorder_mod, "_create_source", lambda device, fmt, parent: fake)


def _new_fake_recorder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    fake: _FakeSource | None = None,
) -> tuple[AudioRecorder, _FakeSource, list[Any], list[Any], list[Any], list[Any], Path]:
    """Собрать AudioRecorder на подменённом источнике и подключить сбор сигналов."""
    fake = fake or _FakeSource()
    _install_fake(monkeypatch, fake)
    rec = AudioRecorder(device=_FakeDevice())
    levels: list[float] = []
    errors: list[str] = []
    finished: list[str] = []
    elapsed: list[float] = []
    rec.level_changed.connect(levels.append)
    rec.error.connect(errors.append)
    rec.finished.connect(finished.append)
    rec.elapsed_changed.connect(elapsed.append)
    return rec, fake, levels, errors, finished, elapsed, tmp_path / "voice.wav"


# ----------------------------------------------------------------------- формат, уровень, WAV


def test_audio_format_is_16bit_mono_44100():
    fmt = make_audio_format()
    assert fmt.isValid()
    assert fmt.sampleRate() == SAMPLE_RATE == 44100
    assert fmt.channelCount() == 1
    assert fmt.sampleFormat() == QAudioFormat.SampleFormat.Int16
    assert fmt.bytesPerFrame() == BYTES_PER_FRAME == 2
    assert fmt.bytesPerSample() == 2


def test_pcm_level_silence_empty_and_odd_bytes():
    assert pcm_level(b"") == 0.0
    assert pcm_level(b"\x00") == 0.0
    assert pcm_level(b"\x00\x00" * 2048) == 0.0
    assert pcm_level(b"\x7f") == 0.0


def test_pcm_level_matches_rms_and_applies_gain():
    pcm = _sine_pcm(0.1, freq=440.0, amplitude=0.25)
    raw_rms = 0.25 / math.sqrt(2.0)
    assert pcm_level(pcm, gain=1.0) == pytest.approx(raw_rms, abs=0.005)
    assert pcm_level(pcm) == pytest.approx(min(1.0, raw_rms * recorder_mod.LEVEL_GAIN), abs=0.01)
    # Нечётный хвостовой байт не влияет на уровень.
    assert pcm_level(pcm + b"\x7f") == pytest.approx(pcm_level(pcm), abs=1e-12)


def test_pcm_level_is_clamped_to_unit_interval():
    loud = array.array("h", [32767, -32768] * 500)
    if sys.byteorder != "little":
        loud.byteswap()
    assert pcm_level(loud.tobytes()) == 1.0
    assert pcm_level(loud.tobytes(), gain=0.0) == 0.0
    assert pcm_level(loud.tobytes(), gain=-5.0) == 0.0
    quiet = _sine_pcm(0.05, amplitude=0.01)
    assert 0.0 < pcm_level(quiet) < 1.0


def test_write_wav_header_duration_and_payload(tmp_path):
    pcm = _sine_pcm(0.5)
    target = tmp_path / "voice.wav"
    result = write_wav(str(target), pcm)
    assert result == str(target)
    assert target.is_file()

    with wave.open(result, "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 44100
        assert wav.getcomptype() == "NONE"
        assert wav.getnframes() == 22050
        assert wav.getnframes() / wav.getframerate() == pytest.approx(0.5)
        assert wav.readframes(wav.getnframes()) == pcm

    raw = target.read_bytes()
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    assert raw[12:16] == b"fmt "
    assert raw[36:40] == b"data"
    assert int.from_bytes(raw[4:8], "little") == len(raw) - 8
    assert int.from_bytes(raw[40:44], "little") == len(pcm) == 44100
    # 16 бит PCM, моно, 44100 Гц, byte rate 88200, block align 2.
    assert raw[20:22] == (1).to_bytes(2, "little")
    assert raw[22:24] == (1).to_bytes(2, "little")
    assert raw[24:28] == (44100).to_bytes(4, "little")
    assert raw[28:32] == (88200).to_bytes(4, "little")
    assert raw[32:34] == (2).to_bytes(2, "little")
    assert raw[34:36] == (16).to_bytes(2, "little")


def test_write_wav_drops_incomplete_last_sample(tmp_path):
    pcm = _sine_pcm(0.1)
    path = write_wav(tmp_path / "odd.wav", pcm + b"\x7f")
    with wave.open(path, "rb") as wav:
        assert wav.getnframes() == len(pcm) // BYTES_PER_FRAME
        assert wav.readframes(wav.getnframes()) == pcm


def test_write_wav_empty_pcm_is_valid_zero_length(tmp_path):
    target = tmp_path / "empty.wav"
    path = write_wav(target, b"")
    assert Path(path) == target
    with wave.open(path, "rb") as wav:
        assert wav.getparams()[:4] == (1, 2, 44100, 0)
        assert wav.readframes(0) == b""
    assert target.stat().st_size == 44


def test_write_wav_overwrites_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "voice.wav"
    write_wav(target, b"\x00\x00" * 1000)
    pcm = _sine_pcm(0.1)
    write_wav(target, pcm)
    with wave.open(str(target), "rb") as wav:
        assert wav.getnframes() == len(pcm) // BYTES_PER_FRAME
        assert wav.readframes(wav.getnframes()) == pcm
    assert [p.name for p in tmp_path.iterdir()] == ["voice.wav"]


def test_write_wav_missing_directory_raises_oserror_and_leaves_nothing(tmp_path):
    missing = tmp_path / "nope" / "voice.wav"
    with pytest.raises(OSError):
        write_wav(missing, _sine_pcm(0.1))
    assert not missing.exists()


# ------------------------------------------------------------------------------ API без железа


def test_constructor_accepts_parent_path_or_keyword_path(qt_app, tmp_path):
    target = str(tmp_path / "one.wav")
    rec = AudioRecorder(target)
    assert rec.output_path == target
    assert rec.parent() is None

    parent = QObject()
    rec_with_parent = AudioRecorder(parent)
    assert rec_with_parent.parent() is parent
    assert rec_with_parent.output_path is None

    rec_keyword = AudioRecorder(path=tmp_path / "two.wav")
    assert rec_keyword.output_path == str(tmp_path / "two.wav")

    rec_pathlike = AudioRecorder(tmp_path / "three.wav")
    assert rec_pathlike.output_path == str(tmp_path / "three.wav")

    with pytest.raises(TypeError):
        AudioRecorder(target, path=str(tmp_path / "other.wav"))


def test_start_without_path_reports_error(qt_app, tmp_path):
    rec = AudioRecorder(device=_FakeDevice())
    errors: list[str] = []
    rec.error.connect(errors.append)
    assert rec.start() is False
    assert errors and "Не указан путь" in errors[0]
    assert rec.last_error == errors[0]
    assert rec.is_recording is False

    errors.clear()
    assert rec.start("") is False
    assert errors and "Не указан путь" in errors[0]
    assert list(tmp_path.iterdir()) == []


def test_start_without_microphone_reports_error(qt_app, tmp_path, monkeypatch):
    monkeypatch.setattr(recorder_mod, "_default_input", lambda: None)
    rec = AudioRecorder()
    errors: list[str] = []
    rec.error.connect(errors.append)
    target = tmp_path / "nested" / "voice.wav"
    assert rec.start(str(target)) is False
    assert errors == ["Микрофон не найден. Подключите микрофон и попробуйте снова."]
    assert rec.last_error == errors[0]
    assert rec.is_recording is False
    assert rec.elapsed_seconds == 0.0
    assert not target.exists()
    assert not target.parent.exists()  # без микрофона папки не создаём
    assert rec.device_name() == ""


def test_start_with_unsupported_format_reports_error(qt_app, tmp_path):
    rec = AudioRecorder(device=_FakeDevice("Старый микрофон", supported=False))
    errors: list[str] = []
    rec.error.connect(errors.append)
    target = tmp_path / "voice.wav"
    assert rec.start(str(target)) is False
    assert errors and "не поддерживает" in errors[0]
    assert "Старый микрофон" in errors[0]
    assert "44100" in errors[0]
    assert not rec.is_recording
    assert not target.exists()


def test_start_rejects_directory_as_path(qt_app, tmp_path):
    rec = AudioRecorder(device=_FakeDevice())
    errors: list[str] = []
    rec.error.connect(errors.append)
    assert rec.start(str(tmp_path)) is False
    assert errors and "папку" in errors[0]
    assert not rec.is_recording


def test_device_name_prefers_selected_device_then_default(qt_app, monkeypatch):
    rec = AudioRecorder(device=_FakeDevice("USB-микрофон"))
    assert rec.device_name() == "USB-микрофон"

    monkeypatch.setattr(recorder_mod, "_default_input", lambda: _FakeDevice("Встроенный микрофон"))
    assert AudioRecorder().device_name() == "Встроенный микрофон"

    monkeypatch.setattr(recorder_mod, "_default_input", lambda: None)
    assert AudioRecorder().device_name() == ""


def test_default_input_falls_back_to_first_available_device(monkeypatch):
    class _Devices:
        @staticmethod
        def defaultAudioInput():
            return _FakeDevice("", is_null=True)

        @staticmethod
        def audioInputs():
            return [_FakeDevice("", is_null=True), _FakeDevice("Запасной микрофон")]

    monkeypatch.setattr(recorder_mod, "QMediaDevices", _Devices)
    device = recorder_mod._default_input()
    assert device is not None
    assert device.description() == "Запасной микрофон"

    class _NoDevices:
        @staticmethod
        def defaultAudioInput():
            return _FakeDevice("", is_null=True)

        @staticmethod
        def audioInputs():
            return []

    monkeypatch.setattr(recorder_mod, "QMediaDevices", _NoDevices)
    assert recorder_mod._default_input() is None


def test_start_failure_from_source_reports_access_error(qt_app, tmp_path, monkeypatch):
    fake = _FakeSource(io_ok=False, start_error=QtAudio.Error.OpenError)
    _install_fake(monkeypatch, fake)
    rec = AudioRecorder(device=_FakeDevice())
    errors: list[str] = []
    rec.error.connect(errors.append)
    target = tmp_path / "voice.wav"
    assert rec.start(str(target)) is False
    assert errors and "доступ" in errors[0]
    assert "микрофон" in errors[0].lower()
    assert rec.last_error == errors[0]
    assert not rec.is_recording
    assert not target.exists()
    assert fake.stop_calls == 1
    assert fake.stateChanged.slots == []


def test_start_failure_without_error_code_has_clear_message(qt_app, tmp_path, monkeypatch):
    fake = _FakeSource(io_ok=False, start_error=QtAudio.Error.NoError)
    _install_fake(monkeypatch, fake)
    rec = AudioRecorder(device=_FakeDevice())
    errors: list[str] = []
    rec.error.connect(errors.append)
    assert rec.start(str(tmp_path / "voice.wav")) is False
    assert errors and "Не удалось начать запись" in errors[0]
    assert not rec.is_recording


def test_source_constructor_exception_is_reported_not_raised(qt_app, tmp_path, monkeypatch):
    def boom(device, fmt, parent):
        raise RuntimeError("нет плагина multimedia")

    monkeypatch.setattr(recorder_mod, "_create_source", boom)
    rec = AudioRecorder(device=_FakeDevice())
    errors: list[str] = []
    rec.error.connect(errors.append)
    target = tmp_path / "voice.wav"
    assert rec.start(str(target)) is False
    assert errors and "Не удалось начать запись" in errors[0]
    assert "нет плагина multimedia" in errors[0]
    assert not rec.is_recording
    assert not target.exists()


# ------------------------------------------------------------------- сценарии с подменой источника


def test_fake_recording_writes_valid_wav_and_signals(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target)) is True
    assert rec.is_recording is True
    assert target.parent.is_dir()
    assert fake.start_calls == 1
    assert fake.buffer_frame_count == int(SAMPLE_RATE * recorder_mod.BUFFER_SECONDS)
    assert elapsed == [0.0]

    first = _sine_pcm(0.1, amplitude=0.25)
    second = _sine_pcm(0.25, amplitude=0.5)
    fake.feed(first)
    rec._poll()
    assert rec.elapsed_seconds == pytest.approx(0.1, abs=1e-4)
    assert levels[-1] == pytest.approx(pcm_level(first), abs=1e-9)
    assert 0.0 < levels[-1] <= 1.0
    assert fake.pending == bytearray()

    fake.feed(second)
    rec._poll()
    assert rec.elapsed_seconds == pytest.approx(0.35, abs=1e-4)
    assert elapsed[-1] == pytest.approx(0.35, abs=1e-4)
    assert 0.0 < levels[-1] <= 1.0

    saved = rec.stop()
    assert saved == str(target)
    assert rec.is_recording is False
    assert rec.elapsed_seconds == pytest.approx(0.35, abs=1e-4)
    assert rec.output_path == str(target)
    assert finished == [str(target)]
    assert errors == []
    assert rec.last_error == ""
    assert levels[-1] == 0.0  # индикатор сбрасывается после остановки
    assert fake.stop_calls == 1
    assert fake.stateChanged.slots == []

    with wave.open(saved, "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 44100
        assert wav.getcomptype() == "NONE"
        assert wav.getnframes() == (len(first) + len(second)) // BYTES_PER_FRAME
        assert wav.readframes(wav.getnframes()) == first + second


def test_stop_reads_remaining_buffer_before_closing(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    fake.feed(_sine_pcm(0.3, amplitude=0.4))
    # _poll не вызывали: данные лежат в буфере источника до самого stop().
    saved = rec.stop()
    assert saved == str(target)
    assert finished == [str(target)]
    assert errors == []
    with wave.open(saved, "rb") as wav:
        assert wav.getnframes() == int(round(0.3 * SAMPLE_RATE))
    assert rec.elapsed_seconds == pytest.approx(0.3, abs=1e-4)


def test_stop_too_short_reports_error_and_creates_no_file(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    fake.feed(_sine_pcm(0.1, amplitude=0.3))
    rec._poll()
    assert rec.elapsed_seconds == pytest.approx(0.1, abs=1e-4)

    assert rec.stop() is None
    assert rec.is_recording is False
    assert finished == []
    assert len(errors) == 1
    assert "слишком короткая" in errors[0]
    assert "0.10" in errors[0]
    assert rec.last_error == errors[0]
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []
    assert rec.elapsed_seconds == pytest.approx(0.1, abs=1e-4)
    assert fake.stop_calls == 1


def test_stop_immediately_is_too_short(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    assert rec.stop() is None
    assert errors and "слишком короткая" in errors[0]
    assert finished == []
    assert not target.exists()
    assert rec.elapsed_seconds == 0.0


def test_cancel_discards_without_signals_and_resets(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    fake.feed(_sine_pcm(0.4, amplitude=0.3))
    rec._poll()
    assert rec.is_recording
    assert rec.elapsed_seconds > 0.3

    rec.cancel()
    assert rec.is_recording is False
    assert rec.elapsed_seconds == 0.0
    assert rec.output_path is None
    assert rec.last_error == ""
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []
    assert errors == []
    assert finished == []
    assert levels[-1] == 0.0
    assert elapsed[-1] == 0.0  # таймер в UI тоже получает сброс
    assert fake.stop_calls == 1
    assert fake.stateChanged.slots == []
    assert rec.stop() is None
    assert errors == [] and finished == []
    rec.cancel()  # повторная отмена — без сигналов
    assert errors == [] and finished == []


def test_start_when_already_recording_reports_error(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    fake.feed(_sine_pcm(0.3))
    rec._poll()
    other = tmp_path / "other.wav"
    assert rec.start(str(other)) is False
    assert errors and "уже идёт" in errors[-1]
    assert rec.is_recording is True
    assert fake.start_calls == 1
    assert rec.output_path == str(target)

    assert rec.stop() == str(target)
    assert finished == [str(target)]
    assert not other.exists()


def test_device_error_finalizes_partial_recording(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    chunk = _sine_pcm(0.4, amplitude=0.3)
    fake.feed(chunk)
    rec._poll()
    fake.fail(QtAudio.Error.IOError)

    rec._poll()  # таймер заметил ошибку устройства
    assert rec.is_recording is False
    assert len(errors) == 1
    assert "ввода-вывода" in errors[0]
    assert rec.last_error == errors[0]
    assert finished == [str(target)]
    assert rec.elapsed_seconds == pytest.approx(0.4, abs=1e-4)
    assert rec.output_path == str(target)
    assert fake.stop_calls == 1
    assert fake.stateChanged.slots == []
    with wave.open(str(target), "rb") as wav:
        assert wav.getnframes() == len(chunk) // BYTES_PER_FRAME
        assert wav.readframes(wav.getnframes()) == chunk

    # Запись уже завершена: stop() не дублирует сигналы и возвращает None.
    assert rec.stop() is None
    assert len(errors) == 1
    assert finished == [str(target)]


def test_device_error_on_too_short_recording_discards_partial(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    fake.feed(_sine_pcm(0.05))
    rec._poll()
    fake.fail(QtAudio.Error.FatalError)
    rec._poll()

    assert rec.is_recording is False
    assert finished == []
    assert len(errors) == 1
    assert "Критическая" in errors[0]
    assert "слишком короткая" in errors[0]
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []
    assert fake.stop_calls == 1


def test_state_changed_stop_finalizes_recording(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    chunk = _sine_pcm(0.3, amplitude=0.2)
    fake.feed(chunk)
    rec._poll()

    # Устройство само остановилось (например, его выдернули) без кода ошибки.
    fake._state = QtAudio.State.StoppedState
    fake._error = QtAudio.Error.NoError
    fake.stateChanged.emit()

    assert rec.is_recording is False
    assert errors and "неожиданно остановилась" in errors[0]
    assert finished == [str(target)]
    with wave.open(str(target), "rb") as wav:
        assert wav.getnframes() == len(chunk) // BYTES_PER_FRAME
        assert wav.readframes(wav.getnframes()) == chunk
    assert fake.stop_calls == 1
    assert fake.stateChanged.slots == []


def test_stop_without_recording_is_silent_noop(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    events: list[Any] = []
    rec.error.connect(events.append)
    rec.finished.connect(events.append)
    assert rec.stop() is None
    rec.cancel()
    rec.cancel()
    assert events == []
    assert rec.is_recording is False
    assert rec.elapsed_seconds == 0.0
    assert fake.start_calls == 0


def test_save_failure_reports_error_and_does_not_emit_finished(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    assert rec.start(str(target))
    fake.feed(_sine_pcm(0.3))
    rec._poll()

    def broken_write(*args, **kwargs):
        raise OSError("на диске нет места")

    monkeypatch.setattr(recorder_mod, "write_wav", broken_write)
    assert rec.stop() is None
    assert rec.is_recording is False
    assert finished == []
    assert len(errors) == 1
    assert "Не удалось сохранить запись" in errors[0]
    assert "нет места" in errors[0]
    assert rec.last_error == errors[0]


def test_recorder_can_record_again_after_stop(qt_app, tmp_path, monkeypatch):
    rec, fake, levels, errors, finished, elapsed, target = _new_fake_recorder(monkeypatch, tmp_path)
    second = tmp_path / "second.wav"
    chunk = _sine_pcm(0.3, amplitude=0.2)

    assert rec.start(str(target))
    fake.feed(chunk)
    rec._poll()
    assert rec.stop() == str(target)

    assert rec.start(str(second)) is True
    assert rec.is_recording is True
    assert rec.elapsed_seconds == 0.0
    fake.feed(chunk)
    rec._poll()
    assert rec.stop() == str(second)

    assert finished == [str(target), str(second)]
    assert errors == []
    assert rec.output_path == str(second)
    assert fake.start_calls == 2
    for path in (target, second):
        with wave.open(str(path), "rb") as wav:
            assert wav.getnframes() == len(chunk) // BYTES_PER_FRAME


def test_configured_path_used_when_start_has_no_argument(qt_app, tmp_path, monkeypatch):
    fake = _FakeSource()
    _install_fake(monkeypatch, fake)
    target = tmp_path / "from_constructor.wav"
    rec = AudioRecorder(str(target), device=_FakeDevice())
    errors: list[str] = []
    finished: list[str] = []
    rec.error.connect(errors.append)
    rec.finished.connect(finished.append)
    assert rec.start() is True
    fake.feed(_sine_pcm(0.25))
    rec._poll()
    assert rec.stop() == str(target)
    assert finished == [str(target)]
    assert errors == []
    assert target.is_file()


# ------------------------------------------------------ интеграционный тест с настоящим микрофоном


def test_real_microphone_recording_produces_valid_wav(qt_app, tmp_path):
    """Короткая (≈0,7 с) настоящая запись. Без микрофона/доступа — skip."""
    device = recorder_mod._default_input()
    if device is None:
        pytest.skip("Микрофон не найден — интеграционный тест реальной записи пропущен.")
    fmt = make_audio_format()
    try:
        supported = bool(device.isFormatSupported(fmt))
    except Exception as exc:  # pragma: no cover - зависит от драйвера
        pytest.skip(f"Не удалось проверить поддержку формата микрофоном: {exc}")
    if not supported:
        pytest.skip("Микрофон не поддерживает запись 16 бит, моно, 44100 Гц.")

    rec = AudioRecorder()
    levels: list[float] = []
    errors: list[str] = []
    finished: list[str] = []
    elapsed: list[float] = []
    rec.level_changed.connect(levels.append)
    rec.error.connect(errors.append)
    rec.finished.connect(finished.append)
    rec.elapsed_changed.connect(elapsed.append)

    target = tmp_path / "real_voice.wav"
    if not rec.start(str(target)):
        pytest.skip(f"Микрофон недоступен для записи: {rec.last_error or 'причина неизвестна'}")
    try:
        assert rec.device_name() == device.description()
        _spin(700)  # ~0.7 с реального времени
        saved = rec.stop()
    finally:
        if rec.is_recording:
            rec.cancel()

    if saved is None:
        pytest.skip(
            "Микрофон не передал звук за 0,7 с — интеграционный тест пропущен: "
            f"{rec.last_error or 'запись слишком короткая'}"
        )

    assert saved == str(target)
    assert target.is_file()
    assert rec.is_recording is False
    assert finished == [str(target)]
    assert errors == [], f"Во время реальной записи пришли ошибки: {errors}"

    with wave.open(saved, "rb") as wav:
        params = wav.getparams()
        payload = wav.readframes(wav.getnframes())
    assert params.nchannels == 1
    assert params.sampwidth == 2
    assert params.framerate == 44100
    assert params.comptype == "NONE"
    assert len(payload) == params.nframes * params.nchannels * params.sampwidth
    duration = params.nframes / params.framerate
    assert 0.3 <= duration <= 2.0, f"Неожиданная длительность реальной записи: {duration:.3f} с"
    assert rec.elapsed_seconds == pytest.approx(duration, abs=0.05)
    assert levels, "level_changed не приходил во время реальной записи"
    assert all(0.0 <= value <= 1.0 for value in levels)
    assert elapsed, "elapsed_changed не приходил во время реальной записи"
    assert max(elapsed) > 0.0
    assert elapsed == sorted(elapsed), "elapsed_changed должен расти монотонно"
