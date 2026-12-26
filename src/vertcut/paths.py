"""Пути к ресурсам и внешним инструментам (работает из исходников и из установщика)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
APP_ROOT = PACKAGE_DIR.parents[1]
ASSETS_DIR = APP_ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
VENDOR_DIR = APP_ROOT / "vendor"
MODELS_DIR = APP_ROOT / "models"
BIN_DIR = VENDOR_DIR / "bin"


def _first_existing(*candidates: Path) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def find_tool(name: str) -> Path:
    """Найти ffmpeg/ffprobe: сначала в поставке, затем в рабочей папке разработчика, затем в PATH."""
    env_name = f"VERTCUT_{name.upper()}"
    env_value = os.environ.get(env_name)
    if env_value and Path(env_value).exists():
        return Path(env_value)
    exe = name if name.lower().endswith(".exe") else name + ".exe"
    candidates = [
        BIN_DIR / exe,
        APP_ROOT / "video-tools" / "bin" / exe,
        APP_ROOT.parent / "video-tools" / "bin" / exe,
    ]
    found = _first_existing(*candidates)
    if found is not None:
        return found
    which = shutil.which(name)
    if which:
        return Path(which)
    raise FileNotFoundError(
        f"Не найден {name}. Установите VertCut заново или добавьте {name} в PATH."
    )


def find_whisper_model() -> Path:
    """Каталог локальной модели faster-whisper."""
    env_value = os.environ.get("VERTCUT_WHISPER_MODEL")
    if env_value and Path(env_value).exists():
        return Path(env_value)
    candidates = [
        MODELS_DIR / "faster-whisper-small",
        APP_ROOT / "video-tools" / "models" / "faster-whisper-small",
        APP_ROOT.parent / "video-tools" / "models" / "faster-whisper-small",
    ]
    found = _first_existing(*candidates)
    if found is not None:
        return found
    raise FileNotFoundError("Не найдена модель распознавания речи faster-whisper-small.")


def config_dir() -> Path:
    override = os.environ.get("VERTCUT_CONFIG_DIR")
    if override:
        path = Path(override)
    else:
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        path = Path(base) / "VertoCut"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    override = os.environ.get("VERTCUT_CACHE_DIR")
    if override:
        path = Path(override)
    else:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(base) / "VertoCut" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def asset_path(*parts: str) -> Path:
    return ASSETS_DIR.joinpath(*parts)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))
