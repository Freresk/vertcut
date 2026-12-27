"""Медиа-ядро VertCut: ffprobe, кадры, волна и экспорт готового фильма.

Модуль не зависит от Qt. Модуль субтитров (``subtitles.build_ass_text``)
импортируется лениво — только когда экспорт действительно сжигает субтитры,
поэтому media.py можно использовать и тестировать без него.

Публичный API:
    probe_media(path) -> MediaInfo
    extract_frame(path, source_time, width=360, height=640) -> bytes (PNG)
    render_project_frame(project, t, width=360, height=640) -> bytes (PNG)
    waveform_peaks(path, samples=800) -> list[float] (0..1)
    export_project(project, output_path, progress=None, cancel_event=None) -> Path
"""
from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import zlib
from array import array
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .paths import FONTS_DIR, find_tool

__all__ = [
    "MediaInfo",
    "ExportCancelled",
    "probe_media",
    "extract_frame",
    "render_project_frame",
    "waveform_peaks",
    "export_project",
    "extract_audio_track",
    "generate_silence_wav",
]

DEFAULT_WIDTH = 1080
DEFAULT_HEIGHT = 1920
DEFAULT_FPS = 30
AUDIO_RATE = 48000
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_AUDIO_FORMAT = (
    f"aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo"
)
_PROGRESS_INTERVAL = 0.05


@dataclass(frozen=True)
class MediaInfo:
    """Краткая информация о медиафайле (результат ffprobe)."""

    duration: float = 0.0
    has_video: bool = False
    has_audio: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0


class ExportCancelled(RuntimeError):
    """Экспорт был прерван через ``cancel_event``.

    Наследуется от RuntimeError, чтобы общий обработчик ошибок в UI показал
    понятное сообщение «Экспорт отменён.», но при желании отмену можно
    обработать отдельно (``except ExportCancelled``).
    """

    def __init__(self, message: str = "Экспорт отменён.") -> None:
        super().__init__(message)


# --------------------------------------------------------------------------
# Вспомогательные функции
# --------------------------------------------------------------------------


def _no_window_kwargs() -> dict[str, Any]:
    """Не показывать консольное окно ffmpeg, когда приложение работает из GUI."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _decode(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", "replace")


def _tail(text: str, limit: int = 2000) -> str:
    text = (text or "").strip()
    if len(text) > limit:
        text = "…" + text[-limit:]
    return text


def _to_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _parse_rate(value: Any) -> float:
    """Разобрать «30000/1001» или «30» в число кадров в секунду."""
    if not value:
        return 0.0
    text = str(value).strip()
    if "/" in text:
        numerator, _, denominator = text.partition("/")
        top = _to_float(numerator)
        bottom = _to_float(denominator)
        return top / bottom if bottom else 0.0
    return _to_float(text)


def _format_number(value: float) -> str:
    """Компактная запись числа для аргументов ffmpeg (без экспоненты)."""
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _ffprobe_json(src: Path) -> dict[str, Any]:
    exe = find_tool("ffprobe")
    cmd = [
        str(exe), "-v", "error", "-hide_banner", "-print_format", "json",
        "-show_format", "-show_streams", str(src),
    ]
    try:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            **_no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe не ответил вовремя: {src.name}") from exc
    except OSError as exc:
        raise RuntimeError(f"Не удалось запустить ffprobe: {exc}") from exc
    if result.returncode != 0:
        detail = _tail(_decode(result.stderr)) or "неизвестная ошибка ffprobe"
        raise RuntimeError(f"Не удалось прочитать медиафайл «{src.name}»: {detail}")
    try:
        data = json.loads(_decode(result.stdout) or "{}")
    except ValueError as exc:
        raise RuntimeError(f"ffprobe вернул некорректный ответ для «{src.name}»") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"ffprobe вернул некорректный ответ для «{src.name}»")
    return data


def _streams_of(data: dict[str, Any]) -> list[dict[str, Any]]:
    streams = data.get("streams") or []
    return [s for s in streams if isinstance(s, dict)]


def _is_attached_pic(stream: dict[str, Any]) -> bool:
    disposition = stream.get("disposition") or {}
    return bool(isinstance(disposition, dict) and disposition.get("attached_pic"))


def _pick_streams(
    streams: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int | None, int | None]:
    """Вернуть (видеопоток, аудиопоток, позиция видео, позиция аудио).

    Позиции — индексы среди потоков своего типа (для спецификаторов ``v:N`` и
    ``a:N`` в filter_complex). Обложки (attached_pic) пропускаются.
    """
    video: dict[str, Any] | None = None
    audio: dict[str, Any] | None = None
    video_pos: int | None = None
    audio_pos: int | None = None
    video_seen = 0
    audio_seen = 0
    for stream in streams:
        kind = stream.get("codec_type")
        if kind == "video":
            if video is None and not _is_attached_pic(stream):
                video = stream
                video_pos = video_seen
            video_seen += 1
        elif kind == "audio":
            if audio is None:
                audio = stream
                audio_pos = audio_seen
            audio_seen += 1
    return video, audio, video_pos, audio_pos


def _rotation_of(stream: dict[str, Any]) -> int:
    side_data = stream.get("side_data_list") or []
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, dict) and "rotation" in item:
                try:
                    return int(round(float(item["rotation"])))
                except (TypeError, ValueError):
                    pass
    tags = stream.get("tags") or {}
    if isinstance(tags, dict):
        try:
            return int(round(float(tags.get("rotate", 0))))
        except (TypeError, ValueError):
            pass
    return 0


def _media_info_from(data: dict[str, Any]) -> MediaInfo:
    streams = _streams_of(data)
    video, audio, _, _ = _pick_streams(streams)
    fmt = data.get("format") or {}
    if not isinstance(fmt, dict):
        fmt = {}

    durations = [_to_float(fmt.get("duration"))]
    for stream in streams:
        if stream.get("codec_type") in ("video", "audio") and not _is_attached_pic(stream):
            durations.append(_to_float(stream.get("duration")))
    duration = max([d for d in durations if d > 0], default=0.0)

    width = 0
    height = 0
    fps = 0.0
    if video is not None:
        width = int(_to_float(video.get("width")))
        height = int(_to_float(video.get("height")))
        fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
        if fps <= 0:
            frames = _to_float(video.get("nb_frames"))
            stream_duration = _to_float(video.get("duration"))
            if frames > 0 and stream_duration > 0:
                fps = frames / stream_duration
        if abs(_rotation_of(video)) % 180 == 90:
            width, height = height, width
        fps = round(fps, 3) if fps > 0 else 0.0

    return MediaInfo(
        duration=duration,
        has_video=video is not None,
        has_audio=audio is not None,
        width=width,
        height=height,
        fps=fps,
    )


def _require_file(path: str | os.PathLike[str]) -> Path:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Файл не найден: {src}")
    if src.is_dir():
        raise RuntimeError(f"Ожидался медиафайл, а не папка: {src}")
    return src


# --------------------------------------------------------------------------
# ffprobe
# --------------------------------------------------------------------------


def probe_media(path: str | os.PathLike[str]) -> MediaInfo:
    """Прочитать длительность, размеры, fps и наличие дорожек через ffprobe.

    Для аудиофайла ``has_video=False``, ``width=height=0``, ``fps=0``.
    Для файла-картинки вернётся ``duration=0`` и её размеры.
    Отсутствующий файл => FileNotFoundError, ошибка ffprobe => RuntimeError.
    """
    src = _require_file(path)
    return _media_info_from(_ffprobe_json(src))


def _probe_details(src: Path) -> tuple[MediaInfo, int | None, int | None]:
    """Как probe_media, плюс позиции видеопотока и аудиопотока для фильтров."""
    data = _ffprobe_json(src)
    streams = _streams_of(data)
    _, _, video_pos, audio_pos = _pick_streams(streams)
    return _media_info_from(data), video_pos, audio_pos


# --------------------------------------------------------------------------
# Кадры
# --------------------------------------------------------------------------


def _frame_filter(width: int, height: int, flags: str = "bicubic") -> str:
    """Вписать кадр в width×height без искажений и обрезать по центру."""
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags={flags},"
        f"crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1"
    )


def _black_png(width: int, height: int) -> bytes:
    """Чёрный PNG width×height без вызова ffmpeg."""
    w = max(1, int(width))
    h = max(1, int(height))
    row = b"\x00" + b"\x00\x00\x00" * w
    raw = row * h

    def chunk(tag: bytes, payload: bytes) -> bytes:
        body = tag + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _png_size(data: bytes) -> tuple[int, int] | None:
    """Размеры PNG из заголовка IHDR (для проверок и UI-заглушек)."""
    if len(data) < 24 or not data.startswith(_PNG_SIGNATURE) or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _last_png(raw: bytes) -> bytes:
    index = raw.rfind(_PNG_SIGNATURE)
    return raw[index:] if index >= 0 else b""


def _ffmpeg_png_bytes(
    src: Path,
    input_options: Sequence[str],
    video_filter: str,
    *,
    single_frame: bool = True,
    timeout: float = 90.0,
) -> bytes:
    """Декодировать PNG из pipe:1. При любой неудаче вернуть b\"\"."""
    exe = find_tool("ffmpeg")
    cmd = [
        str(exe), "-hide_banner", "-nostdin", "-loglevel", "error",
        *input_options, "-i", str(src),
        "-an", "-sn", "-dn",
    ]
    if single_frame:
        cmd += ["-frames:v", "1"]
    cmd += ["-vf", video_filter, "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
    try:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            **_no_window_kwargs(),
        )
    except (subprocess.TimeoutExpired, OSError):
        return b""
    if result.returncode != 0 or not result.stdout.startswith(_PNG_SIGNATURE):
        return b""
    return result.stdout


def extract_frame(
    path: str | os.PathLike[str],
    source_time: float,
    width: int = 360,
    height: int = 640,
) -> bytes:
    """Кадр исходного файла в момент source_time (секунды) как PNG width×height.

    Кадр масштабируется с сохранением пропорций (увеличение при необходимости)
    и обрезается по центру под нужные пропорции. Если время за концом файла —
    берётся последний кадр; если файл не декодируется как видео — чёрный PNG.
    Отсутствующий файл => FileNotFoundError.
    """
    src = _require_file(path)
    w = max(2, int(width))
    h = max(2, int(height))
    video_filter = _frame_filter(w, h)
    moment = max(0.0, _to_float(source_time))

    # Обычный путь: точный seek (ffmpeg декодирует до нужного кадра).
    frame = _ffmpeg_png_bytes(src, ["-ss", f"{moment:.3f}"], video_filter)
    if frame:
        return frame

    # Не получилось: время могло оказаться за концом файла или у самого края.
    info: MediaInfo | None = None
    try:
        info = probe_media(src)
    except (OSError, RuntimeError):
        info = None
    if info is not None and info.has_video and info.duration > 0:
        late = max(0.0, info.duration - 0.05)
        if abs(late - moment) > 0.0005:
            frame = _ffmpeg_png_bytes(src, ["-ss", f"{late:.3f}"], video_filter)
            if frame:
                return frame
        # Последний кадр: декодируем хвост файла и берём последний PNG.
        tail = _ffmpeg_png_bytes(
            src, ["-sseof", "-0.5"], video_filter, single_frame=False,
        )
        frame = _last_png(tail)
        if frame:
            return frame
    return _black_png(w, h)


def render_project_frame(
    project: Any,
    t: float,
    width: int = 360,
    height: int = 640,
) -> bytes:
    """Вертикальный кадр проекта в момент t (глобальное время таймлайна).

    Для t вне видео (а также для пустого проекта, отсутствующих/битых
    исходников) возвращается чёрный PNG — предпросмотр не падает.
    """
    w = max(2, int(width))
    h = max(2, int(height))
    try:
        moment = float(t)
    except (TypeError, ValueError):
        return _black_png(w, h)
    if not math.isfinite(moment) or moment < 0:
        return _black_png(w, h)
    try:
        located = project.source_time_at("video", moment)
    except Exception:
        located = None
    if not located:
        return _black_png(w, h)
    clip, source_time = located
    clip_path = getattr(clip, "path", "")
    if not clip_path or not Path(clip_path).exists():
        return _black_png(w, h)
    try:
        return extract_frame(clip_path, source_time, w, h)
    except Exception:
        return _black_png(w, h)


# --------------------------------------------------------------------------
# Волна
# --------------------------------------------------------------------------


def waveform_peaks(path: str | os.PathLike[str], samples: int = 800) -> list[float]:
    """Пики громкости 0..1 для отрисовки волны (samples точек по всей длине).

    Аудио декодируется ffmpeg в моно 16-бит и делится на samples равных
    интервалов; в каждом берётся максимальный модуль, затем всё нормируется
    на глобальный максимум (самый громкий пик = 1.0). Тишина/нет аудиодорожки
    => список из нулей. Отсутствующий файл => FileNotFoundError.
    """
    count = max(1, int(samples))
    src = _require_file(path)
    exe = find_tool("ffmpeg")
    cmd = [
        str(exe), "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(src), "-vn", "-ac", "1", "-ar", "4000",
        "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    try:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=300,
            **_no_window_kwargs(),
        )
    except (subprocess.TimeoutExpired, OSError):
        return [0.0] * count
    raw = result.stdout or b""
    if result.returncode != 0 or len(raw) < 2:
        return [0.0] * count

    values = array("h")
    values.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if sys.byteorder != "little":
        values.byteswap()
    total = len(values)
    if total <= 0:
        return [0.0] * count

    peaks: list[float] = []
    for index in range(count):
        start = index * total // count
        end = (index + 1) * total // count
        if end <= start:
            peaks.append(0.0)
            continue
        segment = values[start:end]
        peaks.append(float(max(max(segment), -min(segment))))
    loudest = max(peaks)
    if loudest <= 0:
        return [0.0] * count
    return [round(min(1.0, max(0.0, peak / loudest)), 4) for peak in peaks]


# --------------------------------------------------------------------------
# Экспорт
# --------------------------------------------------------------------------

ProgressCallback = Callable[..., Any]


class _ProgressReporter:
    """Переводит внутренний прогресс (секунды таймлайна) в формат callback'а.

    Основной формат VertCut — ``progress(доля 0.0..1.0)`` (так же, как у
    subtitles.transcribe_clip). Дополнительно поддерживается формат
    ``progress(done, total)`` в секундах — его удобно отдавать в QProgressBar
    и уже используют загрузчики. Формат определяется по сигнатуре callback'а
    (а если её получить не удалось — при первом вызове).
    """

    def __init__(self, callback: Callable[..., Any], total: float) -> None:
        self.callback = callback
        self.total = max(float(total), 1e-9)
        self.mode = "unknown"
        try:
            signature = inspect.signature(callback)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            try:
                signature.bind(self.total, self.total)
                self.mode = "two"
            except TypeError:
                self.mode = "one"

    def __call__(self, elapsed: float) -> None:
        seconds = max(0.0, min(float(elapsed), self.total))
        if self.mode == "unknown":
            try:
                self.callback(seconds, self.total)
                self.mode = "two"
                return
            except TypeError:
                self.mode = "one"
        if self.mode == "two":
            self.callback(seconds, self.total)
        else:
            self.callback(seconds / self.total)


def _unlink_quiet(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _stop_process(proc: subprocess.Popen[bytes]) -> None:
    """Аккуратно остановить ffmpeg (terminate, затем kill)."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=3)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def export_project(
    project: Any,
    output_path: str | os.PathLike[str],
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    *,
    preset: str = "medium",
    crf: int = 20,
    audio_bitrate: str = "192k",
    with_subtitles: bool = True,
    keyframe_interval: int | None = None,
) -> Path:
    """Собрать фильм проекта в MP4 (H.264 + AAC) и вернуть путь к результату.

    Параметры:
        project      — Project из project.py (video_clips, audio_clips, ...);
        output_path  — куда сохранить .mp4 (родительские папки создаются);
        progress     — необязательный callable(доля 0.0..1.0), вызывается из
                       потока экспорта примерно 4 раза в секунду и в конце 1.0;
                       дополнительно поддерживается callback вида
                       progress(done_seconds, total_seconds);
        cancel_event — threading.Event; если он установлен, экспорт
                       прерывается, недописанный файл удаляется, а исключение
                       ExportCancelled (подкласс RuntimeError) пробрасывается.

    Возвращает абсолютный Path готового файла. При ошибке ffmpeg бросает
    RuntimeError с понятным текстом и хвостом stderr; готовый файл появляется
    только после успешного завершения (пишется во временный .mp4 рядом и
    атомарно переименовывается).

    Таймлайн: видео V1 идёт последовательно и склеивается вместе со своим
    звуком; клипы V2+ накладываются поверх с заданным размером, положением и
    временем старта; аудиоклипы идут параллельно на дорожках со своим start и
    сводятся в общий микс
    (amix). Если аудио длиннее видео, последний кадр продлевается (tpad).
    Субтитры вжигаются (libass) только когда project.subtitles_enabled и есть
    активные captions; ASS и шрифты копируются во временную папку, ffmpeg
    запускается с cwd=временная папка (относительные пути без спецсимволов).
    """
    output = Path(output_path).expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    output = output.resolve()
    cancel = cancel_event

    if cancel is not None and cancel.is_set():
        raise ExportCancelled()

    sync_layout = getattr(project, "_sync_layout", None)
    if callable(sync_layout):
        sync_layout()
    video_clips = list(getattr(project, "video_clips", []) or [])
    audio_clips = list(getattr(project, "audio_clips", []) or [])
    if not video_clips and not audio_clips:
        raise RuntimeError("Проект пуст: добавьте видео или озвучку перед экспортом.")

    width = int(_to_float(getattr(project, "width", DEFAULT_WIDTH))) or DEFAULT_WIDTH
    height = int(_to_float(getattr(project, "height", DEFAULT_HEIGHT))) or DEFAULT_HEIGHT
    width = max(2, width + (width % 2))  # libx264/yuv420p требуют чётные размеры
    height = max(2, height + (height % 2))
    fps = _to_float(getattr(project, "fps", DEFAULT_FPS)) or DEFAULT_FPS
    if fps <= 0:
        fps = DEFAULT_FPS
    fps_text = f"{fps:.6g}"
    total = float(getattr(project, "duration", 0.0) or 0.0)
    if not math.isfinite(total) or total <= 0.01:
        raise RuntimeError("Длительность проекта нулевая — экспортировать нечего.")

    # Проверяем исходники и запоминаем, какие потоки брать.
    video_sources: list[tuple[Any, Path, MediaInfo, int, int | None]] = []
    for clip in video_clips:
        raw_path = str(getattr(clip, "path", "") or "")
        src = Path(raw_path)
        if not raw_path or not src.exists():
            raise RuntimeError(f"Не найден исходный файл видео: {src}")
        info, video_pos, audio_pos = _probe_details(src)
        if info.has_video is False or video_pos is None:
            raise RuntimeError(f"В файле «{src.name}» нет видеодорожки — его нельзя использовать как видео.")
        if info.duration > 0 and float(getattr(clip, "in_point", 0.0)) >= info.duration - 0.02:
            raise RuntimeError(
                f"Ошибка экспорта (ffmpeg): фрагмент «{getattr(clip, 'title', src.name)}» начинается "
                f"за пределами файла «{src.name}» (длительность файла {info.duration:.2f} с)."
            )
        video_sources.append((clip, src, info, video_pos, audio_pos))

    audio_sources: list[tuple[Any, Path, MediaInfo, int]] = []
    for clip in audio_clips:
        raw_path = str(getattr(clip, "path", "") or "")
        src = Path(raw_path)
        if not raw_path or not src.exists():
            raise RuntimeError(f"Не найден исходный файл аудио: {src}")
        info, _, audio_pos = _probe_details(src)
        if audio_pos is None:
            raise RuntimeError(f"В файле «{src.name}» нет аудиодорожки — его нельзя использовать как аудио.")
        if info.duration > 0 and float(getattr(clip, "in_point", 0.0)) >= info.duration - 0.02:
            raise RuntimeError(
                f"Ошибка экспорта (ffmpeg): аудиофрагмент «{getattr(clip, 'title', src.name)}» начинается "
                f"за пределами файла «{src.name}» (длительность файла {info.duration:.2f} с)."
            )
        audio_sources.append((clip, src, info, audio_pos))

    # Субтитры: только если глобально включены, разрешены и реально есть активные фразы.
    captions: list[Any] = []
    if with_subtitles and getattr(project, "subtitles_enabled", False):
        try:
            captions = list(project.timeline_captions())
        except Exception:
            captions = []
    burn_subtitles = bool(captions)
    report = _ProgressReporter(progress, total) if progress is not None else None

    tmp_output: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="vertcut-export-") as tmp_name:
            tmp = Path(tmp_name)

            subtitles_filter = ""
            if burn_subtitles:
                try:
                    from .subtitles import build_ass_text  # ленивый импорт
                except Exception as exc:  # ImportError или ошибка инициализации
                    raise RuntimeError(f"Не удалось загрузить модуль субтитров: {exc}") from exc
                try:
                    ass_text = build_ass_text(project)
                except Exception as exc:
                    raise RuntimeError(f"Не удалось подготовить субтитры: {exc}") from exc
                if not isinstance(ass_text, str) or not ass_text.strip():
                    raise RuntimeError("Модуль субтитров вернул пустой ASS-файл.")
                (tmp / "subs.ass").write_text(ass_text, encoding="utf-8")

                fonts_dir = tmp / "fonts"
                fonts_dir.mkdir()
                font_count = 0
                try:
                    if FONTS_DIR.is_dir():
                        for font in sorted(FONTS_DIR.iterdir()):
                            if font.is_file() and font.suffix.lower() in (".ttf", ".otf", ".ttc"):
                                shutil.copy2(font, fonts_dir / font.name)
                                font_count += 1
                except OSError:
                    font_count = 0
                sub_options = ["filename=subs.ass"]
                if font_count:
                    sub_options.append("fontsdir=fonts")
                subtitles_filter = "subtitles=" + ":".join(sub_options)

            # ---------------- входы ----------------
            input_args: list[str] = []
            for clip, src, _info, _vp, _ap in video_sources:
                in_point = max(0.0, _to_float(getattr(clip, "in_point", 0.0)))
                duration = max(0.01, _to_float(getattr(clip, "duration", 0.0)))
                input_args += [
                    "-ss", f"{in_point:.6f}", "-t", f"{duration:.6f}", "-i", str(src),
                ]
            for clip, src, _info, _ap in audio_sources:
                in_point = max(0.0, _to_float(getattr(clip, "in_point", 0.0)))
                duration = max(0.01, _to_float(getattr(clip, "duration", 0.0)))
                input_args += [
                    "-ss", f"{in_point:.6f}", "-t", f"{duration:.6f}", "-i", str(src),
                ]

            # ---------------- фильтры ----------------
            # Видео: V1 (track=0) склеивается последовательно и служит фоном;
            # V2+ (track>=1) накладываются поверх со своими размером/позицией/временем.
            # Аудио: каждая звуковая дорожка и звук каждого видео сдвигаются на свой
            # start и микшируются параллельно (amix), а не склеиваются в одну ленту.
            filters: list[str] = []
            video_count = len(video_sources)
            base_video_indices: list[int] = []
            overlay_video_indices: list[int] = []
            audio_labels: list[str] = []

            def audio_chain(source: str, duration: float, start: float, out_label: str) -> str:
                ms = int(round(max(0.0, float(start)) * 1000.0))
                chain = [
                    f"{source}asetpts=PTS-STARTPTS,{_AUDIO_FORMAT}",
                    f"apad=whole_dur={duration:.6f},atrim=duration={duration:.6f},asetpts=PTS-STARTPTS",
                ]
                if ms > 0:
                    chain.append(f"adelay={ms}:all=1")
                chain.append(
                    f"apad=whole_dur={total:.6f},atrim=duration={total:.6f},asetpts=PTS-STARTPTS[{out_label}]"
                )
                return ",".join(chain)

            base_order = sorted(
                (i for i, (c, *_rest) in enumerate(video_sources) if int(_to_float(getattr(c, "track", 0))) == 0),
                key=lambda i: (_to_float(getattr(video_sources[i][0], "start", 0.0)), i),
            )
            last_base_index = base_order[-1] if base_order else None
            for index, (clip, _src, _info, video_pos, audio_pos) in enumerate(video_sources):
                duration = max(0.01, _to_float(getattr(clip, "duration", 0.0)))
                clip_track = max(0, int(_to_float(getattr(clip, "track", 0))))
                start_at = max(0.0, _to_float(getattr(clip, "start", 0.0)))
                factor = min(3.0, max(0.05, _to_float(getattr(clip, "scale", 1.0))))
                scaled_w = max(2, int(round(width * factor / 2.0)) * 2)
                if clip_track == 0:
                    base_video_indices.append(index)
                    # V1 по умолчанию — полноэкранный кадр 9:16; пользователь может уменьшить
                    # и сдвинуть его так же, как наложение. Последний клип V1 продлевается
                    # клонированием кадра до конца более длинного звука/наложения.
                    scaled_h = max(2, int(round(height * factor / 2.0)) * 2)
                    visible_duration = duration
                    if index == last_base_index:
                        visible_duration = max(duration, max(0.0, total - start_at))
                    filters.append(
                        f"[{index}:v:{video_pos}]setpts=PTS-STARTPTS,fps={fps_text},"
                        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                        f"crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1,"
                        f"scale={scaled_w}:{scaled_h}:flags=lanczos,setsar=1,format=yuv420p,"
                        f"tpad=stop_mode=clone:stop=-1,trim=duration={visible_duration:.6f},"
                        f"setpts=PTS-STARTPTS[v{index}]"
                    )
                else:
                    overlay_video_indices.append(index)
                    filters.append(
                        f"[{index}:v:{video_pos}]setpts=PTS-STARTPTS,fps={fps_text},"
                        f"scale={scaled_w}:-2:flags=lanczos,setsar=1,format=yuv420p,"
                        f"trim=duration={duration:.6f},setpts=PTS-STARTPTS[v{index}]"
                    )
                if audio_pos is not None and not bool(getattr(clip, "mute_source_audio", False)):
                    label = f"va{index}"
                    filters.append(audio_chain(
                        f"[{index}:a:{audio_pos}]", duration,
                        max(0.0, _to_float(getattr(clip, "start", 0.0))), label,
                    ))
                    audio_labels.append(label)

            # Чёрный холст на всю длительность, поверх него — все видео по порядку слоёв:
            # сначала V1 по времени, затем наложения V2, V3… (включая уменьшенный V1).
            filters.append(
                f"color=c=black:s={width}x{height}:r={fps_text}:d={total:.6f},"
                f"trim=duration={total:.6f},setsar=1,format=yuv420p[vc0]"
            )
            vc_label = "vc0"
            layers_sorted = sorted(
                range(len(video_sources)),
                key=lambda i: (
                    int(_to_float(getattr(video_sources[i][0], "track", 0))),
                    _to_float(getattr(video_sources[i][0], "start", 0.0)),
                    i,
                ),
            )
            for index in layers_sorted:
                clip = video_sources[index][0]
                start_at = max(0.0, _to_float(getattr(clip, "start", 0.0)))
                xn = min(1.0, max(0.0, _to_float(getattr(clip, "x", 0.5))))
                yn = min(1.0, max(0.0, _to_float(getattr(clip, "y", 0.5))))
                filters.append(f"[v{index}]setpts=PTS-STARTPTS+{start_at:.6f}/TB[ov{index}]")
                next_label = f"vc_{index}"
                filters.append(
                    f"[{vc_label}][ov{index}]overlay=x='{xn:.6f}*W-w/2':y='{yn:.6f}*H-h/2':"
                    f"eof_action=pass:shortest=0[{next_label}]"
                )
                vc_label = next_label

            for offset, (clip, _src, _info, audio_pos) in enumerate(audio_sources):
                index = video_count + offset
                label = f"ua{offset}"
                filters.append(audio_chain(
                    f"[{index}:a:{audio_pos}]",
                    max(0.01, _to_float(getattr(clip, "duration", 0.0))),
                    max(0.0, _to_float(getattr(clip, "start", 0.0))),
                    label,
                ))
                audio_labels.append(label)

            audio_count = len(audio_labels)
            if audio_count == 0:
                filters.append(
                    f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_RATE},"
                    f"atrim=duration={total:.6f},asetpts=PTS-STARTPTS,{_AUDIO_FORMAT}[aout]"
                )
            elif audio_count == 1:
                label = audio_labels[0]
                filters.append(f"[{label}]anull[aout]")
            else:
                joined = "".join(f"[{label}]" for label in audio_labels)
                filters.append(
                    f"{joined}amix=inputs={audio_count}:duration=longest:dropout_transition=0:normalize=0,"
                    f"atrim=duration={total:.6f},asetpts=PTS-STARTPTS[aout]"
                )

            if subtitles_filter:
                filters.append(f"[{vc_label}]{subtitles_filter},format=yuv420p[vout]")
            else:
                filters.append(f"[{vc_label}]null[vout]")

            filter_graph = ";".join(filters)

            # ---------------- запуск ----------------
            output.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name_out = tempfile.mkstemp(
                prefix=f".{output.stem}.part-", suffix=".mp4", dir=str(output.parent),
            )
            os.close(fd)
            tmp_output = Path(tmp_name_out)

            exe = find_tool("ffmpeg")
            cmd = [
                str(exe), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                *input_args,
                "-filter_complex", filter_graph,
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", str(preset), "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
                *(["-g", str(int(keyframe_interval))] if keyframe_interval else []),
                "-c:a", "aac", "-b:a", str(audio_bitrate), "-ar", str(AUDIO_RATE), "-ac", "2",
                "-movflags", "+faststart",
                "-t", f"{total:.6f}",
                "-progress", "pipe:1", "-stats_period", "0.25", "-nostats",
                "-f", "mp4",
                str(tmp_output),
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(tmp),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    **_no_window_kwargs(),
                )
            except OSError as exc:
                raise RuntimeError(f"Не удалось запустить ffmpeg: {exc}") from exc

            state = {"seconds": 0.0}
            stderr_tail: deque[str] = deque(maxlen=80)

            def _read_stdout() -> None:
                stream = proc.stdout
                if stream is None:
                    return
                try:
                    for raw_line in stream:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if line.startswith(("out_time_us=", "out_time_ms=")):
                            # Оба поля ffmpeg пишет в микросекундах.
                            try:
                                micros = int(line.split("=", 1)[1])
                            except (ValueError, IndexError):
                                continue
                            if micros >= 0:
                                seconds = micros / 1_000_000.0
                                if seconds > state["seconds"]:
                                    state["seconds"] = seconds
                        elif line == "progress=end":
                            state["seconds"] = total
                except (OSError, ValueError):
                    pass

            def _read_stderr() -> None:
                stream = proc.stderr
                if stream is None:
                    return
                try:
                    for raw_line in stream:
                        text = raw_line.decode("utf-8", "replace").rstrip()
                        if text:
                            stderr_tail.append(text)
                except (OSError, ValueError):
                    pass

            stdout_thread = threading.Thread(
                target=_read_stdout, name="vertcut-ffmpeg-progress", daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_read_stderr, name="vertcut-ffmpeg-stderr", daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            last_reported = -1.0
            cancelled = False
            try:
                if report is not None:
                    report(0.0)
                    last_reported = 0.0
                while True:
                    if cancel is not None and cancel.is_set():
                        cancelled = True
                        break
                    if proc.poll() is not None:
                        break
                    if report is not None and total > 0:
                        # 1.0 приберегаем для успешного завершения.
                        elapsed = min(state["seconds"], total * 0.999)
                        if elapsed - last_reported >= total * 0.002 and elapsed > last_reported:
                            report(elapsed)
                            last_reported = elapsed
                    try:
                        proc.wait(timeout=_PROGRESS_INTERVAL)
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                # Ошибка в callback прогресса или иной сбой: глушим ffmpeg.
                _stop_process(proc)
                stdout_thread.join(timeout=3.0)
                stderr_thread.join(timeout=3.0)
                raise

            if cancelled:
                _stop_process(proc)
                stdout_thread.join(timeout=3.0)
                stderr_thread.join(timeout=3.0)
                raise ExportCancelled()

            returncode = proc.wait()
            stdout_thread.join(timeout=5.0)
            stderr_thread.join(timeout=5.0)
            stderr_text = _tail("\n".join(stderr_tail))
            if returncode != 0:
                detail = stderr_text or "ffmpeg завершился с ошибкой без сообщения"
                # На Windows код возврата приходит беззнаковым (0xFFFFFFEA и т.п.).
                exit_code = returncode - 0x100000000 if returncode > 0x7FFFFFFF else returncode
                raise RuntimeError(f"Ошибка экспорта (ffmpeg, код {exit_code}):\n{detail}")
            if not tmp_output.exists() or tmp_output.stat().st_size == 0:
                detail = stderr_text or "ffmpeg не создал выходной файл"
                raise RuntimeError(f"Ошибка экспорта: {detail}")

            if report is not None:
                report(total)
            os.replace(tmp_output, output)
            tmp_output = None
            return output
    finally:
        _unlink_quiet(tmp_output)


def extract_audio_track(
    video_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    start: float = 0.0,
    end: float | None = None,
    sample_rate: int = AUDIO_RATE,
    channels: int = 2,
) -> Path:
    """Извлечь звук видео в WAV (PCM 16 бит) за интервал [start; end] исходника.

    Если end не задан — до конца файла. Возвращает абсолютный путь к WAV.
    При отсутствии звуковой дорожки выбрасывает понятный RuntimeError.
    """
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Не найден исходный видеофайл: {src}")
    info, _video_pos, audio_pos = _probe_details(src)
    if audio_pos is None or not info.has_audio:
        raise RuntimeError(f"В файле «{src.name}» нет звуковой дорожки.")
    try:
        start_f = max(0.0, float(start))
    except (TypeError, ValueError):
        start_f = 0.0
    source_duration = float(info.duration or 0.0)
    if end is None:
        end_f = source_duration
    else:
        try:
            end_f = float(end)
        except (TypeError, ValueError):
            end_f = source_duration
    if source_duration > 0:
        end_f = min(end_f, source_duration)
    if end_f - start_f <= 0.01:
        raise RuntimeError("Выбранный интервал слишком короткий для извлечения звука.")
    duration = end_f - start_f
    output = Path(output_path).expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.stem}.part-", suffix=".wav", dir=str(output.parent))
    os.close(fd)
    tmp_output = Path(tmp_name)
    try:
        exe = find_tool("ffmpeg")
        cmd = [
            str(exe), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{start_f:.6f}", "-t", f"{duration:.6f}", "-i", str(src),
            "-vn", "-map", f"0:a:{audio_pos}", "-ac", str(max(1, int(channels))),
            "-ar", str(max(8000, int(sample_rate))), "-c:a", "pcm_s16le",
            "-f", "wav", str(tmp_output),
        ]
        try:
            proc = subprocess.run(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=300, **_no_window_kwargs(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Не удалось запустить извлечение звука: {exc}") from exc
        if proc.returncode != 0:
            tail = _tail((proc.stderr or b"").decode("utf-8", errors="replace"))
            raise RuntimeError(f"Не удалось извлечь звук из видео:\n{tail or 'ffmpeg завершился с ошибкой'}")
        if not tmp_output.exists() or tmp_output.stat().st_size <= 44:
            raise RuntimeError("Извлечение звука не дало результата: файл пуст.")
        os.replace(tmp_output, output)
        return output
    finally:
        _unlink_quiet(tmp_output)


def generate_silence_wav(
    duration: float,
    output_path: str | os.PathLike[str],
    *,
    sample_rate: int = AUDIO_RATE,
    channels: int = 2,
) -> Path:
    """Создать WAV из тишины заданной длительности (для выравнивания аудиоклипов)."""
    try:
        seconds = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("Некорректная длительность тишины.") from exc
    if seconds <= 0.005:
        raise ValueError("Длительность тишины должна быть больше нуля.")
    output = Path(output_path).expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.stem}.part-", suffix=".wav", dir=str(output.parent))
    os.close(fd)
    tmp_output = Path(tmp_name)
    try:
        layout = "stereo" if int(channels) >= 2 else "mono"
        cmd = [
            str(find_tool("ffmpeg")), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"anullsrc=channel_layout={layout}:sample_rate={int(sample_rate)}",
            "-t", f"{seconds:.6f}", "-c:a", "pcm_s16le", "-ar", str(int(sample_rate)),
            "-ac", str(max(1, int(channels))), "-f", "wav", str(tmp_output),
        ]
        proc = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=120, **_no_window_kwargs(),
        )
        if proc.returncode != 0 or not tmp_output.exists() or tmp_output.stat().st_size <= 44:
            tail = _tail((proc.stderr or b"").decode("utf-8", errors="replace"))
            raise RuntimeError(f"Не удалось создать тишину для аудиоряда:\n{tail.strip() or 'ffmpeg завершился с ошибкой'}")
        os.replace(tmp_output, output)
        return output
    finally:
        _unlink_quiet(tmp_output)
