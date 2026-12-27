"""Быстрый низколатентный прокси для превью и покадровое чтение из него.

Прокси — маленький MP4 (360×640 для 9:16) с тем же видеорядом, что у проекта,
и сведённым звуком. Он собирается через общий ffmpeg-конвейер экспорта в
режиме ultrafast. QMediaPlayer проигрывает его плавно, а для перемотки на
паузе кадры читаются из прокси через PyAV за десятки миллисекунд (без
запуска отдельного ffmpeg на каждый кадр).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Callable

import av
from PIL import Image

from . import media

PROXY_SHORT_SIDE = 360
PROXY_PRESET = "ultrafast"
PROXY_CRF = 28
PROXY_AUDIO_BITRATE = "96k"
PROXY_KEYFRAME_INTERVAL = 30


def proxy_size(project: Any) -> tuple[int, int]:
    """Размер прокси с сохранением пропорций проекта и чётными сторонами."""
    try:
        w = max(2, int(getattr(project, "width", 1080) or 1080))
        h = max(2, int(getattr(project, "height", 1920) or 1920))
    except (TypeError, ValueError):
        w, h = 1080, 1920
    short = PROXY_SHORT_SIDE
    if w <= h:
        pw = short
        ph = int(round(short * h / w / 2.0)) * 2
    else:
        ph = short
        pw = int(round(short * w / h / 2.0)) * 2
    return max(2, pw), max(2, ph)


def proxy_fingerprint(project: Any) -> str:
    """Хеш только тех полей проекта, от которых зависит видео/звук прокси.

    Субтитры, их стиль, названия и выбранный клип сюда не входят — их правка
    не должна пересобирать прокси. Порядок клипов и границы входят.
    """
    payload: dict[str, Any] = {
        "w": int(getattr(project, "width", 1080) or 1080),
        "h": int(getattr(project, "height", 1920) or 1920),
        "fps": float(getattr(project, "fps", 30) or 30),
        "video": [],
        "audio": [],
    }
    sync_layout = getattr(project, "_sync_layout", None)
    if callable(sync_layout):
        sync_layout()
    for clip in getattr(project, "video_clips", []) or []:
        payload["video"].append({
            "path": str(getattr(clip, "path", "") or ""),
            "in": round(float(getattr(clip, "in_point", 0.0) or 0.0), 4),
            "out": round(float(getattr(clip, "out_point", 0.0) or 0.0), 4),
            "mute": bool(getattr(clip, "mute_source_audio", False)),
            "track": int(getattr(clip, "track", 0) or 0),
            "start": round(float(getattr(clip, "start", 0.0) or 0.0), 4),
            "scale": round(float(getattr(clip, "scale", 1.0) or 1.0), 4),
            "x": round(float(getattr(clip, "x", 0.5) if getattr(clip, "x", None) is not None else 0.5), 4),
            "y": round(float(getattr(clip, "y", 0.5) if getattr(clip, "y", None) is not None else 0.5), 4),
        })
    for clip in getattr(project, "audio_clips", []) or []:
        payload["audio"].append({
            "path": str(getattr(clip, "path", "") or ""),
            "in": round(float(getattr(clip, "in_point", 0.0) or 0.0), 4),
            "out": round(float(getattr(clip, "out_point", 0.0) or 0.0), 4),
            "track": int(getattr(clip, "track", 0) or 0),
            "start": round(float(getattr(clip, "start", 0.0) or 0.0), 4),
        })
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def render_preview_proxy(
    project: Any,
    output_path: str | os.PathLike[str],
    progress: Callable[[float], Any] | None = None,
    cancel_event: Any = None,
) -> Path:
    """Собрать низколатентный прокси проекта (без вжигания субтитров)."""
    clone = project.clone()
    pw, ph = proxy_size(clone)
    clone.width, clone.height = pw, ph
    clone.subtitles_enabled = False
    return media.export_project(
        clone,
        output_path,
        progress=progress,
        cancel_event=cancel_event,
        preset=PROXY_PRESET,
        crf=PROXY_CRF,
        audio_bitrate=PROXY_AUDIO_BITRATE,
        with_subtitles=False,
        keyframe_interval=PROXY_KEYFRAME_INTERVAL,
    )


def extract_proxy_frame(proxy_path: str | os.PathLike[str], time: float, width: int = 360, height: int = 640) -> bytes:
    """Прочитать PNG-кадр прокси в момент time через PyAV (быстро, без subprocess)."""
    path = str(proxy_path)
    target = max(0.0, float(time))
    last_error: Exception | None = None
    for attempt in (0, 1):
        container = None
        try:
            container = av.open(path)
            stream = container.streams.video[0]
            duration = 0.0
            try:
                if container.duration:
                    duration = float(container.duration) / 1_000_000.0
                elif stream.duration and stream.time_base:
                    duration = float(stream.duration * stream.time_base)
            except Exception:  # noqa: BLE001
                duration = 0.0
            wanted = target
            if duration > 0:
                wanted = min(wanted, max(0.0, duration - 0.035))
            if attempt == 0:
                try:
                    ts = int(wanted / float(stream.time_base))
                    container.seek(ts, stream=stream, backward=True, any_frame=False)
                except Exception:  # noqa: BLE001
                    pass
            chosen = None
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                chosen = frame
                if frame.time + 0.008 >= wanted:
                    break
            if chosen is None:
                raise RuntimeError("В прокси не найден кадр")
            image = chosen.to_image().convert("RGB")
            if image.size != (int(width), int(height)):
                image = image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:  # noqa: BLE001
                    pass
        if attempt == 1:
            break
    raise RuntimeError(f"Не удалось прочитать кадр из прокси: {last_error}")


def extract_source_frame(
    source_path: str | os.PathLike[str],
    time: float,
    *,
    max_side: int = 640,
) -> tuple[bytes, int, int]:
    """Быстро достать один кадр исходника (PyAV) для живого композита превью.

    Возвращает PNG-байты и реальные размеры уменьшенного кадра. В отличие от
    ``render_project_frame`` не запускает ffmpeg и не зависит от числа клипов,
    поэтому трансформацию геометрии можно показывать сразу, не дожидаясь
    пересборки полного прокси.
    """
    path = str(source_path)
    target = max(0.0, float(time))
    last_error: Exception | None = None
    for attempt in (0, 1):
        container = None
        try:
            container = av.open(path)
            stream = container.streams.video[0]
            duration = 0.0
            try:
                if container.duration:
                    duration = float(container.duration) / 1_000_000.0
                elif stream.duration and stream.time_base:
                    duration = float(stream.duration * stream.time_base)
            except Exception:  # noqa: BLE001
                duration = 0.0
            wanted = target
            if duration > 0:
                wanted = min(wanted, max(0.0, duration - 0.035))
            if attempt == 0:
                try:
                    ts = int(wanted / float(stream.time_base))
                    container.seek(ts, stream=stream, backward=True, any_frame=False)
                except Exception:  # noqa: BLE001
                    pass
            chosen = None
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                chosen = frame
                if frame.time + 0.008 >= wanted:
                    break
            if chosen is None:
                raise RuntimeError("В исходнике не найден кадр")
            image = chosen.to_image().convert("RGB")
            limit = max(64, int(max_side))
            if max(image.size) > limit:
                image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue(), int(image.width), int(image.height)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:  # noqa: BLE001
                    pass
        if attempt == 1:
            break
    raise RuntimeError(f"Не удалось прочитать кадр исходника: {last_error}")
