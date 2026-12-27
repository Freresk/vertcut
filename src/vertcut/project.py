"""Модель проекта VertCut и чистые операции монтажа.

В модели нет Qt: её можно тестировать отдельно. Клипы хранятся плоскими
списками с полями track и start: видео- и аудиодорожки идут параллельно.
Субтитры каждого аудиоклипа хранятся в координатах исходного файла; это
позволяет разрезать и обрезать озвучку, не теряя привязку слов к звуку.
"""
from __future__ import annotations

import copy
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

PROJECT_FORMAT = "vertcut-project"
PROJECT_VERSION = 4
PROJECT_EXTENSION = ".vcut"
MIN_CLIP_DURATION = 0.20


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def fmt_time(seconds: float) -> str:
    """00:12.4 — удобная короткая запись времени для интерфейса."""
    seconds = max(0.0, float(seconds or 0.0))
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:04.1f}"


def fmt_clock(seconds: float) -> str:
    """00:12 — запись для длительности."""
    total = int(round(max(0.0, float(seconds or 0.0))))
    return f"{total // 60:02d}:{total % 60:02d}"


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


@dataclass
class CaptionWord:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {"start": round(float(self.start), 4), "end": round(float(self.end), 4), "text": self.text}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaptionWord":
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", data.get("start", 0.0))),
            text=str(data.get("text", "")),
        )


@dataclass
class Caption:
    start: float
    end: float
    text: str
    words: list[CaptionWord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Caption":
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            text=str(data.get("text", "")),
            words=[CaptionWord.from_dict(w) for w in data.get("words", [])],
        )


@dataclass
class VideoClip:
    path: str
    title: str
    source_duration: float
    in_point: float = 0.0
    out_point: float = 0.0
    mute_source_audio: bool = False
    track: int = 0
    start: float = 0.0
    scale: float = 1.0
    x: float = 0.5
    y: float = 0.5
    aspect: float = 0.0  # ширина/высота исходника; 0 — неизвестно (9:16 для наложений)
    id: str = field(default_factory=new_id)

    def __post_init__(self) -> None:
        if self.out_point <= 0:
            self.out_point = float(self.source_duration)
        self.in_point = _clamp(self.in_point, 0.0, max(0.0, self.source_duration - MIN_CLIP_DURATION))
        self.out_point = _clamp(self.out_point, self.in_point + MIN_CLIP_DURATION, self.source_duration)
        self.mute_source_audio = bool(self.mute_source_audio)
        self.track = max(0, int(self.track))
        self.start = max(0.0, float(self.start))
        self.scale = _clamp(float(self.scale), 0.1, 3.0)
        self.x = _clamp(float(self.x), 0.0, 1.0)
        self.y = _clamp(float(self.y), 0.0, 1.0)
        raw_aspect = float(self.aspect)
        self.aspect = _clamp(raw_aspect, 0.05, 20.0) if raw_aspect > 0 else 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.out_point - self.in_point)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "title": self.title,
            "source_duration": round(self.source_duration, 4),
            "in_point": round(self.in_point, 4),
            "out_point": round(self.out_point, 4),
            "mute_source_audio": bool(self.mute_source_audio),
            "track": int(self.track),
            "start": round(self.start, 4),
            "scale": round(self.scale, 4),
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "aspect": round(self.aspect, 5),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VideoClip":
        return cls(
            id=str(data.get("id") or new_id()),
            path=str(data.get("path", "")),
            title=str(data.get("title") or Path(str(data.get("path", ""))).stem or "Видео"),
            source_duration=float(data.get("source_duration", 0.0)),
            in_point=float(data.get("in_point", 0.0)),
            out_point=float(data.get("out_point", data.get("source_duration", 0.0))),
            mute_source_audio=bool(data.get("mute_source_audio", False)),
            track=int(data.get("track", 0) or 0),
            start=float(data.get("start", 0.0) or 0.0),
            scale=float(data.get("scale", 1.0) if data.get("scale") is not None else 1.0),
            x=float(data.get("x", 0.5) if data.get("x") is not None else 0.5),
            y=float(data.get("y", 0.5) if data.get("y") is not None else 0.5),
            aspect=float(data.get("aspect", 0.0) or 0.0),
        )


@dataclass
class AudioClip:
    path: str
    title: str
    source_duration: float
    in_point: float = 0.0
    out_point: float = 0.0
    kind: str = "voice"  # voice | music
    captions_enabled: bool = True
    captions: list[Caption] = field(default_factory=list)
    track: int = 0
    start: float = 0.0
    id: str = field(default_factory=new_id)

    def __post_init__(self) -> None:
        if self.out_point <= 0:
            self.out_point = float(self.source_duration)
        self.in_point = _clamp(self.in_point, 0.0, max(0.0, self.source_duration - MIN_CLIP_DURATION))
        self.out_point = _clamp(self.out_point, self.in_point + MIN_CLIP_DURATION, self.source_duration)
        if self.kind not in ("voice", "music"):
            self.kind = "voice"
        self.captions_enabled = bool(self.captions_enabled)
        self.track = max(0, int(self.track))
        self.start = max(0.0, float(self.start))

    @property
    def duration(self) -> float:
        return max(0.0, self.out_point - self.in_point)

    @property
    def is_voice(self) -> bool:
        return self.kind == "voice"

    def caption_count(self) -> int:
        return sum(1 for c in self.captions if c.end > self.in_point + 0.001 and c.start < self.out_point - 0.001)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "title": self.title,
            "source_duration": round(self.source_duration, 4),
            "in_point": round(self.in_point, 4),
            "out_point": round(self.out_point, 4),
            "kind": self.kind,
            "captions_enabled": self.captions_enabled,
            "captions": [c.to_dict() for c in self.captions],
            "track": int(self.track),
            "start": round(self.start, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AudioClip":
        return cls(
            id=str(data.get("id") or new_id()),
            path=str(data.get("path", "")),
            title=str(data.get("title") or Path(str(data.get("path", ""))).stem or "Аудио"),
            source_duration=float(data.get("source_duration", 0.0)),
            in_point=float(data.get("in_point", 0.0)),
            out_point=float(data.get("out_point", data.get("source_duration", 0.0))),
            kind=str(data.get("kind", "voice")),
            captions_enabled=bool(data.get("captions_enabled", str(data.get("kind", "voice")) == "voice")),
            captions=[Caption.from_dict(c) for c in data.get("captions", [])],
            track=int(data.get("track", 0) or 0),
            start=float(data.get("start", 0.0) or 0.0),
        )


@dataclass
class SubtitleStyle:
    """Стиль из примера: крупный жирный Montserrat, заглавные, белый + жёлтый активный слог."""

    font_size: float = 86.0
    text_color: str = "#FFFFFF"
    highlight_color: str = "#FFE34D"
    outline_color: str = "#000000"
    outline_width: float = 6.0
    shadow: float = 2.0
    uppercase: bool = True
    max_words: int = 4
    max_chars: int = 24
    max_duration: float = 2.8
    position_x: float = 0.5
    position_y: float = 0.74

    def to_dict(self) -> dict[str, Any]:
        return {
            "font_size": round(float(self.font_size), 2),
            "text_color": self.text_color,
            "highlight_color": self.highlight_color,
            "outline_color": self.outline_color,
            "outline_width": round(float(self.outline_width), 2),
            "shadow": round(float(self.shadow), 2),
            "uppercase": bool(self.uppercase),
            "max_words": int(self.max_words),
            "max_chars": int(self.max_chars),
            "max_duration": round(float(self.max_duration), 2),
            "position_x": round(float(self.position_x), 4),
            "position_y": round(float(self.position_y), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SubtitleStyle":
        data = data or {}
        default = cls()
        out = cls()
        out.font_size = _clamp(float(data.get("font_size", default.font_size)), 36, 160)
        out.text_color = str(data.get("text_color", default.text_color))
        out.highlight_color = str(data.get("highlight_color", default.highlight_color))
        out.outline_color = str(data.get("outline_color", default.outline_color))
        out.outline_width = _clamp(float(data.get("outline_width", default.outline_width)), 0, 16)
        out.shadow = _clamp(float(data.get("shadow", default.shadow)), 0, 10)
        out.uppercase = bool(data.get("uppercase", default.uppercase))
        out.max_words = int(_clamp(int(data.get("max_words", default.max_words)), 1, 8))
        out.max_chars = int(_clamp(int(data.get("max_chars", default.max_chars)), 8, 40))
        out.max_duration = _clamp(float(data.get("max_duration", default.max_duration)), 0.8, 6.0)
        out.position_x = _clamp(float(data.get("position_x", default.position_x)), 0.03, 0.97)
        out.position_y = _clamp(float(data.get("position_y", default.position_y)), 0.03, 0.97)
        return out


@dataclass
class Project:
    name: str = "Новый проект"
    width: int = 1080
    height: int = 1920
    fps: int = 30
    video_clips: list[VideoClip] = field(default_factory=list)
    audio_clips: list[AudioClip] = field(default_factory=list)
    subtitles_enabled: bool = True
    subtitle_style: SubtitleStyle = field(default_factory=SubtitleStyle)
    path: str = field(default="", repr=False, compare=False)

    # ---------- длительности и поиск ----------
    def _sync_layout(self) -> None:
        """Починить старты у «сырых» списков клипов (старые тесты/импорт без add_video)."""
        base = [c for c in self.video_clips if c.track == 0]
        # Сырой список из тестов/старого импорта: несколько клипов V1 без start
        # (все нули) раскладываем последовательно. Осознанно расставленные времена,
        # в том числе с промежутками после перетаскивания, не трогаем.
        if len(base) > 1 and all(abs(c.start) <= 1e-9 for c in base):
            _reflow_track0(self, "video")
        audio0 = [c for c in self.audio_clips if c.track == 0]
        if len(audio0) > 1 and all(abs(c.start) <= 1e-9 for c in audio0):
            # Старый формат: несколько аудиофрагментов без start — последовательная лента A1.
            _reflow_track0(self, "audio")

    @property
    def video_duration(self) -> float:
        """Конец самой поздней видеодорожки (базовой или наложенной)."""
        self._sync_layout()
        return max((c.start + c.duration for c in self.video_clips), default=0.0)

    @property
    def base_video_duration(self) -> float:
        """Длительность основного видеоряда (дорожка V1, track=0)."""
        self._sync_layout()
        return max((c.start + c.duration for c in self.video_clips if c.track == 0), default=0.0)

    @property
    def audio_duration(self) -> float:
        """Конец самой поздней аудиодорожки (дорожки идут параллельно)."""
        self._sync_layout()
        return max((c.start + c.duration for c in self.audio_clips), default=0.0)

    @property
    def duration(self) -> float:
        """Полная длительность таймлайна: все дорожки идут параллельно."""
        return max(self.video_duration, self.audio_duration)

    @property
    def video_track_count(self) -> int:
        return len({c.track for c in self.video_clips}) or 1

    @property
    def audio_track_count(self) -> int:
        return len({c.track for c in self.audio_clips})

    def track_clips(self, track: str) -> list[Any]:
        return self.video_clips if track == "video" else self.audio_clips

    def _lanes(self, track: str) -> list[tuple[int, list[Any]]]:
        self._sync_layout()
        clips = self.track_clips(track)
        if track == "video":
            indices = sorted({0, *(c.track for c in clips)})
        else:
            indices = sorted({c.track for c in clips})
            if not indices:
                indices = [0]
        result: list[tuple[int, list[Any]]] = []
        for index in indices:
            lane = sorted((c for c in clips if c.track == index), key=lambda c: c.start)
            result.append((index, lane))
        return result

    def video_lanes(self) -> list[tuple[int, list[VideoClip]]]:
        """Дорожки видео: (номер, клипы). V1 — основа, V2+ — наложения."""
        return self._lanes("video")  # type: ignore[return-value]

    def audio_lanes(self) -> list[tuple[int, list[AudioClip]]]:
        """Аудиодорожки: (номер, клипы), все дорожки звучат параллельно."""
        return self._lanes("audio")  # type: ignore[return-value]

    def next_video_track(self) -> int:
        """Номер новой дорожки наложения (V2, V3, ... — не V1)."""
        used = [c.track for c in self.video_clips if c.track > 0]
        return (max(used) + 1) if used else 1

    def next_audio_track(self) -> int:
        """Номер новой аудиодорожки: A1 для первого звука, далее A2, A3…"""
        used = [c.track for c in self.audio_clips]
        return (max(used) + 1) if used else 0

    def starts(self, track: str) -> list[float]:
        return [c.start for c in self.track_clips(track)]

    def start_of(self, clip_id: str) -> float | None:
        self._sync_layout()
        found = self.find(clip_id)
        return float(found[2].start) if found else None

    def find(self, clip_id: str) -> tuple[str, int, Any] | None:
        for track in ("video", "audio"):
            for index, clip in enumerate(self.track_clips(track)):
                if clip.id == clip_id:
                    return track, index, clip
        return None

    def clip_at_lane(self, track: str, t: float, track_index: int | None = None) -> tuple[int, Any, float] | None:
        """Клип на дорожке track_index (или первой подходящей) в момент t."""
        self._sync_layout()
        for index, clip in enumerate(self.track_clips(track)):
            if track_index is not None and clip.track != track_index:
                continue
            end = clip.start + clip.duration
            if clip.start <= t < end or abs(t - end) < 1e-6:
                return index, clip, _clamp(t - clip.start, 0.0, clip.duration)
        return None

    def clip_at(self, track: str, t: float) -> tuple[int, Any, float] | None:
        """Совместимый поиск: клип на любой дорожке этого типа в момент t."""
        self._sync_layout()
        for index, clip in enumerate(self.track_clips(track)):
            end = clip.start + clip.duration
            if clip.start <= t < end or abs(t - end) < 1e-6:
                return index, clip, _clamp(t - clip.start, 0.0, clip.duration)
        return None

    def source_time_at(self, track: str, t: float) -> tuple[Any, float] | None:
        found = self.clip_at(track, t)
        if not found:
            return None
        _, clip, local = found
        return clip, _clamp(clip.in_point + local, clip.in_point, clip.out_point)

    def timeline_captions(self) -> list[dict[str, Any]]:
        """Активные субтитры на таймлайне с учётом старта каждой аудиодорожки."""
        if not self.subtitles_enabled:
            return []
        self._sync_layout()
        items: list[dict[str, Any]] = []
        for clip in self.audio_clips:
            if clip.captions_enabled and clip.captions:
                offset = clip.start
                for cap in clip.captions:
                    lo = max(cap.start, clip.in_point)
                    hi = min(cap.end, clip.out_point)
                    if hi - lo <= 0.01:
                        continue
                    mapped_words = []
                    for word in cap.words:
                        wlo = max(word.start, clip.in_point)
                        whi = min(word.end, clip.out_point)
                        if whi - wlo > 0.001:
                            mapped_words.append({
                                "start": offset + wlo - clip.in_point,
                                "end": offset + whi - clip.in_point,
                                "text": word.text,
                            })
                    items.append({
                        "start": offset + lo - clip.in_point,
                        "end": offset + hi - clip.in_point,
                        "text": cap.text,
                        "words": mapped_words,
                        "clip_id": clip.id,
                    })
        items.sort(key=lambda x: (x["start"], x["end"]))
        return items

    def active_caption(self, t: float) -> dict[str, Any] | None:
        """Субтитр, видимый в момент t, и индекс активного слова."""
        for item in self.timeline_captions():
            if item["start"] <= t < item["end"]:
                active = -1
                for i, word in enumerate(item["words"]):
                    if word["start"] <= t < word["end"]:
                        active = i
                        break
                    if t >= word["end"]:
                        active = i
                # Если после последнего слова до конца фразы — оставляем последнее
                # подсвеченным только пока идёт его интервал; в паузе подсветки нет.
                if active >= 0 and not (item["words"][active]["start"] <= t < item["words"][active]["end"]):
                    active = -1
                return {"caption": item, "active_word": active}
        return None

    # ---------- сохранение ----------
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PROJECT_FORMAT,
            "version": PROJECT_VERSION,
            "name": self.name,
            "width": int(self.width),
            "height": int(self.height),
            "fps": int(self.fps),
            "subtitles_enabled": bool(self.subtitles_enabled),
            "subtitle_style": self.subtitle_style.to_dict(),
            "video_clips": [c.to_dict() for c in self.video_clips],
            "audio_clips": [c.to_dict() for c in self.audio_clips],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        if not isinstance(data, dict):
            raise ValueError("Файл проекта повреждён: ожидался JSON-объект.")
        if data.get("format") not in (None, PROJECT_FORMAT):
            raise ValueError("Это не файл проекта VertCut.")
        version = int(data.get("version", 1))
        if version > PROJECT_VERSION:
            raise ValueError("Проект создан более новой версией VertCut. Обновите приложение.")
        project = cls(
            name=str(data.get("name") or "Новый проект"),
            width=int(data.get("width", 1080)),
            height=int(data.get("height", 1920)),
            fps=int(data.get("fps", 30)),
            subtitles_enabled=bool(data.get("subtitles_enabled", True)),
            subtitle_style=SubtitleStyle.from_dict(data.get("subtitle_style")),
        )
        raw_video = [c for c in data.get("video_clips", []) if isinstance(c, dict)]
        raw_audio = [c for c in data.get("audio_clips", []) if isinstance(c, dict)]
        # Старые проекты (без start/track) хранили видео и аудио одной последовательной
        # лентой. Раскладываем её на дорожку V1/A1; новые файлы уже содержат раскладку.
        has_layout = any("start" in c or "track" in c for c in [*raw_video, *raw_audio])
        project.video_clips = [VideoClip.from_dict(c) for c in raw_video]
        project.audio_clips = [AudioClip.from_dict(c) for c in raw_audio]
        if not has_layout:
            _reflow_track0(project, "video")
            _reflow_track0(project, "audio")
        else:
            _sort_by_lane(project, "video")
            _sort_by_lane(project, "audio")
        return project

    def clone(self) -> "Project":
        return Project.from_dict(copy.deepcopy(self.to_dict()))

    def snapshot(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    # Удобные методы-делегаты для виджетов таймлайна. Сама логика — в функциях ниже.
    def trim_clip(self, clip_id: str, in_point: float | None = None, out_point: float | None = None):
        return trim_clip(self, clip_id, in_point=in_point, out_point=out_point)

    def split_clip(self, clip_id: str, t: float | None = None) -> str | None:
        return split_clip(self, clip_id, t)

    def delete_clip(self, clip_id: str) -> bool:
        return delete_clip(self, clip_id)

    def duplicate_clip(self, clip_id: str) -> str | None:
        return duplicate_clip(self, clip_id)

    def join_with_previous(self, clip_id: str) -> bool:
        return join_with_previous(self, clip_id)

    def move_clip(self, clip_id: str, start: float, track: int | None = None) -> bool:
        return move_clip(self, clip_id, start, track=track)


def save_project(project: Project, path: str | os.PathLike[str]) -> None:
    target = Path(path)
    if target.suffix.lower() != PROJECT_EXTENSION:
        target = target.with_suffix(PROJECT_EXTENSION)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    payload = project.to_dict()
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    project.path = str(target)


def load_project(path: str | os.PathLike[str]) -> Project:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"Файл проекта не найден: {source}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Не удалось открыть проект: {exc}") from exc
    project = Project.from_dict(data)
    project.path = str(source)
    # Если исходники лежали рядом с проектом и были перемещены вместе с ним,
    # пробуем восстановить путь по имени файла.
    base = source.parent
    for clip in [*project.video_clips, *project.audio_clips]:
        if clip.path and not Path(clip.path).exists():
            sibling = base / Path(clip.path).name
            if sibling.exists():
                clip.path = str(sibling)
    return project


# ---------------------- Операции монтажа ----------------------


def _sort_by_lane(project: Project, kind: str) -> None:
    project.track_clips(kind).sort(key=lambda c: (int(c.track), float(c.start)))


def _reflow_track0(project: Project, kind: str) -> None:
    """Основной видеоряд V1 всегда непрерывен; для аудио это только импорт старых проектов."""
    base = sorted((c for c in project.track_clips(kind) if c.track == 0), key=lambda c: c.start)
    cursor = 0.0
    for clip in base:
        clip.start = cursor
        cursor += clip.duration
    _sort_by_lane(project, kind)


def _lane_clips(project: Project, kind: str, track_index: int) -> list[Any]:
    return sorted(
        (c for c in project.track_clips(kind) if c.track == track_index),
        key=lambda c: c.start,
    )


def _lane_end(project: Project, kind: str, track_index: int) -> float:
    return max((c.start + c.duration for c in project.track_clips(kind) if c.track == track_index), default=0.0)


def _track_start(project: Project, track: str, clip_id: str) -> float | None:
    found = project.find(clip_id)
    return float(found[2].start) if found else None


def add_video(
    project: Project,
    path: str,
    source_duration: float,
    title: str | None = None,
    *,
    track: int = 0,
    start: float | None = None,
    scale: float = 1.0,
    x: float = 0.5,
    y: float = 0.5,
    aspect: float = 0.0,
    mute_source_audio: bool = False,
) -> VideoClip:
    """Добавить видео. V1 (track=0) — основной видеоряд, track>=1 — наложение поверх."""
    if source_duration < MIN_CLIP_DURATION:
        raise ValueError("Видео слишком короткое (меньше 0,2 секунды).")
    track = max(0, int(track))
    if track == 0:
        start_at = _lane_end(project, "video", 0)
    elif start is None:
        start_at = _lane_end(project, "video", track)
    else:
        start_at = max(0.0, float(start))
    clip = VideoClip(
        path=str(path),
        title=title or Path(path).stem,
        source_duration=float(source_duration),
        in_point=0.0,
        out_point=float(source_duration),
        track=track,
        start=start_at,
        scale=scale,
        x=x,
        y=y,
        aspect=aspect,
        mute_source_audio=bool(mute_source_audio),
    )
    project.video_clips.append(clip)
    _sort_by_lane(project, "video")
    return clip


def add_audio(
    project: Project,
    path: str,
    source_duration: float,
    kind: str = "voice",
    title: str | None = None,
    captions_enabled: bool | None = None,
    *,
    track: int = 0,
    start: float | None = None,
) -> AudioClip:
    """Добавить аудио на дорожку track. Без явного start клип дописывается в конец дорожки."""
    if source_duration < MIN_CLIP_DURATION:
        raise ValueError("Аудио слишком короткое (меньше 0,2 секунды).")
    if kind not in ("voice", "music"):
        kind = "voice"
    track = max(0, int(track))
    if start is None:
        start_at = _lane_end(project, "audio", track)
    else:
        start_at = max(0.0, float(start))
    clip = AudioClip(
        path=str(path),
        title=title or Path(path).stem,
        source_duration=float(source_duration),
        in_point=0.0,
        out_point=float(source_duration),
        kind=kind,
        captions_enabled=(kind == "voice") if captions_enabled is None else bool(captions_enabled),
        track=track,
        start=start_at,
    )
    project.audio_clips.append(clip)
    _sort_by_lane(project, "audio")
    return clip


def trim_clip(
    project: Project,
    clip_id: str,
    in_point: float | None = None,
    out_point: float | None = None,
) -> tuple[float, float]:
    """Изменить границы клипа. Возвращает новые (in_point, out_point).

    У видео (любой дорожки) и аудио track>0 обрезка слева сдвигает старт так,
    чтобы правый край остался на месте. Остальные клипы не сдвигаются.
    """
    found = project.find(clip_id)
    if not found:
        raise ValueError("Клип не найден.")
    track, _, clip = found
    old_in = float(clip.in_point)
    new_in = clip.in_point if in_point is None else float(in_point)
    new_out = clip.out_point if out_point is None else float(out_point)
    new_in = _clamp(new_in, 0.0, clip.source_duration - MIN_CLIP_DURATION)
    new_out = _clamp(new_out, 0.0, clip.source_duration)
    if new_out - new_in < MIN_CLIP_DURATION:
        raise ValueError(f"Минимальная длина фрагмента — {MIN_CLIP_DURATION:.1f} с.")
    if (track == "video" or clip.track > 0) and abs(new_in - old_in) > 1e-9:
        clip.start = max(0.0, clip.start + (new_in - old_in))
    clip.in_point = new_in
    clip.out_point = new_out
    _sort_by_lane(project, track)
    return new_in, new_out


def _split_entity(entity: Any, cut_source: float) -> Any:
    """Разделить клип в точке исходника cut_source; исходный объект станет левой частью."""
    if cut_source <= entity.in_point + MIN_CLIP_DURATION - 1e-9:
        raise ValueError("Слишком близко к началу фрагмента.")
    if cut_source >= entity.out_point - MIN_CLIP_DURATION + 1e-9:
        raise ValueError("Слишком близко к концу фрагмента.")
    right = type(entity)(
        path=entity.path,
        title=entity.title,
        source_duration=entity.source_duration,
        in_point=cut_source,
        out_point=entity.out_point,
        track=entity.track,
        start=entity.start,
    )
    entity.out_point = cut_source
    if isinstance(entity, VideoClip):
        right.mute_source_audio = entity.mute_source_audio
        right.scale = entity.scale
        right.x = entity.x
        right.y = entity.y
        right.aspect = entity.aspect
    if isinstance(entity, AudioClip):
        right.kind = entity.kind
        right.captions_enabled = entity.captions_enabled
        right.captions = copy.deepcopy(entity.captions)
    return right


def _split_one(project: Project, found: tuple[str, int, Any], t: float) -> str | None:
    track, index, clip = found
    local = float(t) - float(clip.start)
    if local <= MIN_CLIP_DURATION - 1e-9 or local >= clip.duration - MIN_CLIP_DURATION + 1e-9:
        return None
    cut_source = clip.in_point + local
    try:
        right = _split_entity(clip, cut_source)
    except ValueError:
        return None
    right.start = clip.start + clip.duration
    project.track_clips(track).insert(index + 1, right)
    _sort_by_lane(project, track)
    return right.id


def split_clip(project: Project, clip_id: str, t: float | None = None) -> str | None:
    """Разделить конкретный клип. t — глобальное время таймлайна; без t — пополам."""
    found = project.find(clip_id)
    if not found:
        return None
    clip = found[2]
    if t is None:
        t = clip.start + clip.duration / 2.0
    return _split_one(project, found, float(t))


def split_at(
    project: Project,
    t: float,
    clip_id: str | None = None,
    track: str | None = None,
) -> list[str]:
    """Разрезать клип под курсором.

    Если выбран clip_id — только его. Иначе режем по одному клипу на каждой
    дорожке выбранного типа (по умолчанию видео и аудио), пересекающему курсор.
    """
    created: list[str] = []
    if clip_id:
        found = project.find(clip_id)
        if not found:
            return []
        right_id = _split_one(project, found, float(t))
        return [right_id] if right_id else []
    kinds = [track] if track else ["video", "audio"]
    for kind in kinds:
        for _track_index, lane in project._lanes(kind):
            for clip in list(lane):
                if clip.start + MIN_CLIP_DURATION - 1e-9 <= t <= clip.start + clip.duration - MIN_CLIP_DURATION + 1e-9:
                    found = project.find(clip.id)
                    if not found:
                        continue
                    right_id = _split_one(project, found, float(t))
                    if right_id:
                        created.append(right_id)
    return created


def delete_clip(project: Project, clip_id: str) -> bool:
    found = project.find(clip_id)
    if not found:
        return False
    track, index, clip = found
    del project.track_clips(track)[index]
    _sort_by_lane(project, track)
    return True


def duplicate_clip(project: Project, clip_id: str) -> str | None:
    found = project.find(clip_id)
    if not found:
        return None
    track, index, clip = found
    copied = copy.deepcopy(clip)
    copied.id = new_id()
    copied.start = clip.start + clip.duration
    project.track_clips(track).insert(index + 1, copied)
    _sort_by_lane(project, track)
    return copied.id


def can_join_with_previous(project: Project, clip_id: str) -> bool:
    found = project.find(clip_id)
    if not found:
        return False
    track, _index, clip = found
    lane = _lane_clips(project, track, clip.track)
    pos = next((i for i, c in enumerate(lane) if c.id == clip.id), -1)
    if pos <= 0:
        return False
    prev = lane[pos - 1]
    if type(prev) is not type(clip) or prev.track != clip.track:
        return False
    if Path(prev.path) != Path(clip.path):
        return False
    if abs(prev.out_point - clip.in_point) > 0.05:
        return False
    if abs((prev.start + prev.duration) - clip.start) > 0.05:
        return False
    if isinstance(prev, AudioClip) and prev.kind != clip.kind:
        return False
    return True


def join_with_previous(project: Project, clip_id: str) -> bool:
    """Склеить соседние части одного исходника, если они непрерывны по времени."""
    found = project.find(clip_id)
    if not found or not can_join_with_previous(project, clip_id):
        return False
    track, _index, clip = found
    lane = _lane_clips(project, track, clip.track)
    pos = next(i for i, c in enumerate(lane) if c.id == clip.id)
    prev = lane[pos - 1]
    prev.out_point = clip.out_point
    if isinstance(prev, AudioClip) and isinstance(clip, AudioClip):
        prev.captions_enabled = bool(prev.captions_enabled or clip.captions_enabled)
        seen = {(round(c.start, 4), round(c.end, 4), c.text) for c in prev.captions}
        for cap in clip.captions:
            key = (round(cap.start, 4), round(cap.end, 4), cap.text)
            if key not in seen:
                prev.captions.append(copy.deepcopy(cap))
                seen.add(key)
        prev.captions.sort(key=lambda c: (c.start, c.end))
    project.track_clips(track).remove(clip)
    _sort_by_lane(project, track)
    return True


def reorder_clip(project: Project, clip_id: str, direction: int) -> bool:
    """Переставить видео по времени среди соседей своей дорожки.

    Для видео любого слоя меняются местами старты с соседним по времени клипом
    (позиции остальных клипов сохраняются). Для устаревшей плотной ленты A1
    сохраняется прежний порядок «вплотную».
    """
    found = project.find(clip_id)
    if not found:
        return False
    track, _index, clip = found
    lane = _lane_clips(project, track, clip.track)
    pos = next((i for i, c in enumerate(lane) if c.id == clip.id), -1)
    target = pos + (-1 if direction < 0 else 1)
    if pos < 0 or target < 0 or target >= len(lane):
        return False
    if track == "video":
        other = lane[target]
        clip.start, other.start = other.start, clip.start
        _sort_by_lane(project, "video")
        return True
    if clip.track != 0:
        return False
    cursor = min(c.start for c in lane)
    lane[pos], lane[target] = lane[target], lane[pos]
    for item in lane:
        item.start = cursor
        cursor += item.duration
    _sort_by_lane(project, track)
    return True


def move_clip(project: Project, clip_id: str, start: float, track: int | None = None) -> bool:
    """Свободно переместить клип по времени и/или на другую дорожку того же типа.

    Для видео доступны любые дорожки V1, V2, …; для аудио — A1, A2, ….
    Другие клипы не сдвигаются; перекрытия на одной дорожке допустимы.
    """
    found = project.find(clip_id)
    if not found:
        return False
    kind, _index, clip = found
    new_track = clip.track if track is None else max(0, int(track))
    clip.start = max(0.0, round(float(start), 4))
    clip.track = new_track
    _sort_by_lane(project, kind)
    return True


def set_captions(project: Project, audio_clip_id: str, captions: Iterable[Caption]) -> bool:
    found = project.find(audio_clip_id)
    if not found or found[0] != "audio":
        return False
    clip: AudioClip = found[2]
    clip.captions = sorted(copy.deepcopy(list(captions)), key=lambda c: (c.start, c.end))
    return True


def apply_ai_cuts(
    project: Project,
    clip_id: str,
    ranges: Iterable[tuple[float, float] | dict[str, Any]],
    mode: str = "replace",
) -> list[str]:
    """Применить выбранные ИИ моменты к выбранному видеоклипу."""
    found = project.find(clip_id)
    if not found or found[0] != "video":
        raise ValueError("Выберите видеоклип для ИИ-нарезки.")
    _, index, clip = found  # type: ignore[misc]
    parsed: list[tuple[float, float]] = []
    for item in ranges:
        if isinstance(item, dict):
            start, end = float(item.get("start", 0.0)), float(item.get("end", 0.0))
        else:
            start, end = float(item[0]), float(item[1])
        start = _clamp(start, clip.in_point, clip.out_point)
        end = _clamp(end, clip.in_point, clip.out_point)
        if end - start >= MIN_CLIP_DURATION:
            parsed.append((start, end))
    if not parsed:
        raise ValueError("ИИ не вернул ни одного корректного фрагмента.")
    parsed.sort()
    merged: list[list[float]] = []
    for start, end in parsed:
        if merged and start < merged[-1][1] - 0.05:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    created: list[VideoClip] = []
    cursor = clip.start + clip.duration if mode == "after" else clip.start
    for n, (start, end) in enumerate(merged, 1):
        new_clip = VideoClip(
            path=clip.path,
            title=f"{clip.title} · ИИ {n}",
            source_duration=clip.source_duration,
            in_point=start,
            out_point=end,
            mute_source_audio=clip.mute_source_audio,
            track=clip.track,
            start=cursor,
            scale=clip.scale,
            x=clip.x,
            y=clip.y,
            aspect=clip.aspect,
        )
        created.append(new_clip)
        cursor += new_clip.duration
    original_end = clip.start + clip.duration
    created_end = cursor
    following = [
        other for other in project.video_clips
        if other.id != clip.id and other.track == clip.track
        and other.start >= original_end - 1e-6
    ]
    shift = created_end - original_end
    for other in following:
        other.start = max(0.0, other.start + shift)
    clips = project.video_clips
    position = clips.index(clip)
    if mode == "replace":
        clips[position:position + 1] = created
    else:
        clips[position + 1:position + 1] = created
    _sort_by_lane(project, "video")
    return [c.id for c in created]
