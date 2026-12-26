"""Пользовательские настройки VertCut (хранятся только локально)."""
from __future__ import annotations

import json
import os
from typing import Any

from .paths import config_dir

DEFAULTS: dict[str, Any] = {
    "api_key": "",
    "api_base": "https://api.deepseek.com",
    "api_model": "deepseek-chat",
    "auto_update_check": True,
    "last_update_check": 0.0,
    "whisper_language": "",
    "recent_projects": [],
}


def config_path():
    return config_dir() / "config.json"


def load_config() -> dict[str, Any]:
    data = dict(DEFAULTS)
    path = config_path()
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in DEFAULTS if k in loaded})
    except (OSError, ValueError):
        pass
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not data.get("api_key") and env_key:
        data["api_key"] = env_key
    if not isinstance(data.get("recent_projects"), list):
        data["recent_projects"] = []
    return data


def save_config(data: dict[str, Any]) -> None:
    merged = dict(DEFAULTS)
    merged.update({k: data[k] for k in DEFAULTS if k in data})
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def update_config(**changes: Any) -> dict[str, Any]:
    data = load_config()
    data.update(changes)
    save_config(data)
    return data


def remember_recent(path: str, limit: int = 8) -> list[str]:
    data = load_config()
    recent = [p for p in data.get("recent_projects", []) if p != path]
    recent.insert(0, path)
    data["recent_projects"] = recent[:limit]
    save_config(data)
    return data["recent_projects"]
