"""Быстрая сборка звука для предпросмотра (WAV 48 кГц, stereo).

Повторяет логику звука экспорта: звук видеоклипов + наложенные аудиоклипы.
Видео не кодируется, поэтому файл собирается за доли секунды и используется
QMediaPlayer при воспроизведении превью.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .media import MediaInfo, _no_window_kwargs, _probe_details
from .paths import find_tool

AUDIO_RATE = 48000
_AUDIO_FORMAT = f"aresample={AUDIO_RATE},aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo"


def _duration(clip: Any) -> float:
    try:
        return max(0.01, float(getattr(clip, "duration", 0.0)))
    except (TypeError, ValueError):
        return 0.01


def render_preview_audio(project: Any, output_path: str | os.PathLike[str], timeout: float = 120.0) -> Path:
    """Собрать WAV со звуком проекта для превью. Возвращает абсолютный путь."""
    output = Path(output_path).expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    output = output.resolve()
    video_clips = list(getattr(project, "video_clips", []) or [])
    audio_clips = list(getattr(project, "audio_clips", []) or [])
    total = float(getattr(project, "duration", 0.0) or 0.0)
    if total <= 0.01:
        raise RuntimeError("Проект пуст — звук для превью не нужен.")
    output.parent.mkdir(parents=True, exist_ok=True)

    video_sources: list[tuple[Any, Path, MediaInfo, int | None]] = []
    for clip in video_clips:
        src = Path(str(getattr(clip, "path", "") or ""))
        if not src.exists():
            raise RuntimeError(f"Не найден исходный файл видео: {src}")
        info, _vp, audio_pos = _probe_details(src)
        video_sources.append((clip, src, info, audio_pos))
    audio_sources: list[tuple[Any, Path, MediaInfo, int]] = []
    for clip in audio_clips:
        src = Path(str(getattr(clip, "path", "") or ""))
        if not src.exists():
            raise RuntimeError(f"Не найден исходный аудиофайл: {src}")
        info, _vp, audio_pos = _probe_details(src)
        if audio_pos is None:
            raise RuntimeError(f"В файле «{src.name}» нет аудиодорожки.")
        audio_sources.append((clip, src, info, audio_pos))

    tmp = Path(tempfile.mkdtemp(prefix="vertcut-preview-audio-"))
    tmp_output = tmp / "preview.wav"
    try:
        input_args: list[str] = []
        for clip, src, _info, _ap in video_sources:
            input_args += [
                "-ss", f"{max(0.0, float(clip.in_point)):.6f}",
                "-t", f"{_duration(clip):.6f}", "-i", str(src),
            ]
        for clip, src, _info, _ap in audio_sources:
            input_args += [
                "-ss", f"{max(0.0, float(clip.in_point)):.6f}",
                "-t", f"{_duration(clip):.6f}", "-i", str(src),
            ]

        filters: list[str] = []
        video_count = len(video_sources)
        for index, (clip, _src, _info, audio_pos) in enumerate(video_sources):
            duration = _duration(clip)
            if audio_pos is not None:
                filters.append(
                    f"[{index}:a:{audio_pos}]asetpts=PTS-STARTPTS,{_AUDIO_FORMAT},"
                    f"apad=whole_dur={duration:.6f},atrim=duration={duration:.6f},"
                    f"asetpts=PTS-STARTPTS[va{index}]"
                )
            else:
                filters.append(
                    f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_RATE},"
                    f"atrim=duration={duration:.6f},asetpts=PTS-STARTPTS,"
                    f"{_AUDIO_FORMAT}[va{index}]"
                )
        if video_count:
            inputs = "".join(f"[va{i}]" for i in range(video_count))
            filters.append(f"{inputs}concat=n={video_count}:v=0:a=1[vbase]")
            filters.append(
                f"[vbase]apad=whole_dur={total:.6f},atrim=duration={total:.6f},"
                "asetpts=PTS-STARTPTS[abase]"
            )
        else:
            filters.append(
                f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_RATE},"
                f"atrim=duration={total:.6f},asetpts=PTS-STARTPTS,{_AUDIO_FORMAT}[abase]"
            )

        audio_count = len(audio_sources)
        for offset, (clip, _src, _info, audio_pos) in enumerate(audio_sources):
            index = video_count + offset
            duration = _duration(clip)
            filters.append(
                f"[{index}:a:{audio_pos}]asetpts=PTS-STARTPTS,{_AUDIO_FORMAT},"
                f"apad=whole_dur={duration:.6f},atrim=duration={duration:.6f},"
                f"asetpts=PTS-STARTPTS[ua{offset}]"
            )
        if audio_count:
            voice_inputs = "".join(f"[ua{i}]" for i in range(audio_count))
            filters.append(f"{voice_inputs}concat=n={audio_count}:v=0:a=1[vox]")
            filters.append(
                "[abase][vox]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
                f"atrim=duration={total:.6f},asetpts=PTS-STARTPTS[aout]"
            )
        else:
            filters.append("[abase]anull[aout]")

        filter_graph = ";".join(filters)
        cmd = [
            str(find_tool("ffmpeg")), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            *input_args,
            "-filter_complex", filter_graph,
            "-map", "[aout]", "-vn",
            "-c:a", "pcm_s16le", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-t", f"{total:.6f}", "-f", "wav", str(tmp_output),
        ]
        proc = subprocess.run(
            cmd, cwd=str(tmp), stdin=subprocess.DEVNULL, capture_output=True,
            timeout=timeout, **_no_window_kwargs(),
        )
        if proc.returncode != 0 or not tmp_output.exists():
            tail = (proc.stderr or b"").decode("utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"Не удалось подготовить звук превью: {tail.strip() or 'ffmpeg завершился с ошибкой'}")
        os.replace(tmp_output, output)
        return output
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
