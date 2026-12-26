"""Поддерживаемые расширения файлов и фильтры диалогов."""
from __future__ import annotations

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".wmv", ".ts", ".mts"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}

VIDEO_FILTER = "Видео (*.mp4 *.mov *.mkv *.webm *.m4v *.avi *.wmv *.ts *.mts);;Все файлы (*.*)"
AUDIO_FILTER = "Аудио (*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.opus *.wma);;Все файлы (*.*)"
PROJECT_FILTER = "Проект VertCut (*.vcut);;Все файлы (*.*)"
EXPORT_FILTER = "MP4 видео (*.mp4)"


def is_video_path(path: str) -> bool:
    from pathlib import Path

    return Path(path).suffix.lower() in VIDEO_EXTS


def is_audio_path(path: str) -> bool:
    from pathlib import Path

    return Path(path).suffix.lower() in AUDIO_EXTS
