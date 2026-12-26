"""Проверка, загрузка и установка обновлений VertCut с GitHub Releases.

Публичный API (удобен для GUI):

* :func:`check_for_update` — GET ``releases/latest``, вернуть словарь со
  сведениями о новой версии и установщике;
* :func:`download_update` — скачать установщик во временный ``.part``,
  проверить размер и SHA-256 и атомарно переименовать; возвращает путь
  (``DownloadResult`` — строка-путь, у которой есть и доступ по ключам);
* :func:`install_update` — запустить установщик Inno Setup в тихом режиме;
  принимает путь или словарь со сведениями об обновлении.

CLI: ``python -m vertcut.updater --check`` и ``--download``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import requests

from .paths import cache_dir
from .version import APP_VERSION, GITHUB_OWNER, GITHUB_REPO, RELEASES_PAGE

GITHUB_API_ROOT = "https://api.github.com"
LATEST_RELEASE_URL = f"{GITHUB_API_ROOT}/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest"
INSTALLER_PREFIX = "VertCut-Setup-"
INSTALLER_SUFFIX = ".exe"
CHECKSUMS_NAME = "SHA256SUMS.txt"
DOWNLOAD_CHUNK_SIZE = 256 * 1024
DEFAULT_CHECK_TIMEOUT = 15
DEFAULT_DOWNLOAD_TIMEOUT = (15, 180)
USER_AGENT = f"VertCut-Updater/{APP_VERSION}"
INSTALLER_ARGS: tuple[str, ...] = (
    "/VERYSILENT",
    "/SUPPRESSMSGBOXES",
    "/NORESTART",
    "/CLOSEAPPLICATIONS",
    "/FORCECLOSEAPPLICATIONS",
)
MAX_CHECKSUMS_BYTES = 1024 * 1024

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256SUMS_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_SHA256SUMS_ALT_RE = re.compile(
    r"^SHA256\s*\((.+?)\)\s*=\s*([0-9a-fA-F]{64})\s*$", re.IGNORECASE
)

__all__ = [
    "UpdateError",
    "DownloadResult",
    "check_for_update",
    "download_update",
    "install_update",
    "main",
    "GITHUB_OWNER",
    "GITHUB_REPO",
    "APP_VERSION",
    "LATEST_RELEASE_URL",
    "INSTALLER_ARGS",
]


class UpdateError(RuntimeError):
    """Понятная пользователю ошибка проверки/загрузки/установки обновления."""


class DownloadResult(str):
    """Путь к скачанному установщику с доступом к сведениям о загрузке.

    Это настоящая строка с путём: её можно передать в :func:`install_update`,
    ``Path(...)``, ``open(...)``, подставить в f-строку или показать в GUI.
    Дополнительно поддерживается словарный доступ (``result["path"]``,
    ``result["sha256"]``, ``result["size"]``), итерация по ключам и атрибуты
    вроде ``result.sha256``. Неизвестные атрибуты делегируются ``Path``
    (``result.exists()``, ``result.parent`` и т.п.).
    """

    _info: dict[str, Any]

    def __new__(cls, path: Any, info: Mapping[str, Any] | None = None) -> "DownloadResult":
        text = os.fspath(path)
        instance = super().__new__(cls, text)
        data = dict(info or {})
        data["path"] = text
        instance._info = data
        return instance

    @property
    def path(self) -> str:
        return str(self)

    @property
    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def keys(self):
        return self._info.keys()

    def items(self):
        return self._info.items()

    def values(self):
        return self._info.values()

    def get(self, key: str, default: Any = None) -> Any:
        if key == "path":
            return str(self)
        return self._info.get(key, default)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            if key == "path":
                return str(self)
            return self._info[key]
        return super().__getitem__(key)

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, str) and item in self._info:
            return True
        return super().__contains__(item)

    def __getattr__(self, name: str) -> Any:
        try:
            info = object.__getattribute__(self, "_info")
        except AttributeError:
            raise AttributeError(name) from None
        if name in info:
            return info[name]
        try:
            return getattr(Path(str(self)), name)
        except AttributeError:
            raise AttributeError(name) from None

    def __repr__(self) -> str:
        return f"DownloadResult({str(self)!r})"


# ---------------------------------------------------------------------------
# Версии и HTTP
# ---------------------------------------------------------------------------


def _normalize_version(value: Any) -> str:
    text = str(value or "").strip()
    if text[:1] in ("v", "V"):
        text = text[1:].strip()
    return text


def _version_key(value: Any) -> tuple[int, ...]:
    text = str(value or "").strip()
    if text[:1] in ("v", "V"):
        text = text[1:]
    match = re.search(r"(\d+(?:\.\d+)*)", text)
    if not match:
        raise UpdateError(f"Не удалось разобрать версию: {value!r}.")
    numbers = [int(part) for part in match.group(1).split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


def is_newer_version(latest: Any, current: Any) -> bool:
    """Версия ``latest`` новее ``current`` (сравнение числовых частей)."""
    return _version_key(latest) > _version_key(current)


def _github_headers(accept: str = "application/vnd.github+json") -> dict[str, str]:
    return {
        "Accept": accept,
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _download_headers() -> dict[str, str]:
    return {"Accept": "application/octet-stream", "User-Agent": USER_AGENT}


def _status_code(response: Any) -> int:
    try:
        value = getattr(response, "status_code", 200)
        return int(value) if value is not None else 200
    except (TypeError, ValueError):
        return 200


def _response_json(response: Any) -> Any:
    try:
        return response.json()
    except Exception:
        text = getattr(response, "text", "") or ""
        if text.strip():
            try:
                return json.loads(text)
            except (ValueError, TypeError) as exc:
                raise UpdateError("GitHub вернул ответ не в формате JSON.") from exc
        raise UpdateError("GitHub вернул пустой ответ.") from None


def _error_detail(response: Any) -> str:
    try:
        data = response.json()
    except Exception:
        data = None
    if isinstance(data, Mapping):
        message = data.get("message") or data.get("error")
        if message:
            return " ".join(str(message).split())[:300]
    text = getattr(response, "text", "") or ""
    return " ".join(str(text).split())[:300]


def _github_status_error(status: int, response: Any) -> UpdateError:
    detail = _error_detail(response)
    rate_headers = getattr(response, "headers", {}) or {}
    remaining = None
    try:
        remaining = rate_headers.get("X-RateLimit-Remaining")
    except Exception:
        remaining = None
    if status == 404:
        return UpdateError(
            "Релизы VertCut на GitHub не найдены: репозиторий "
            f"https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}, возможно, ещё не опубликован."
        )
    if status in (403, 429) and (status == 429 or remaining == "0" or "rate limit" in detail.lower()):
        return UpdateError(
            "GitHub ограничил частоту запросов. Повторите проверку обновлений через несколько минут."
        )
    if status == 403:
        return UpdateError(
            "GitHub отказал в доступе (код 403)." + (f" {detail}" if detail else "")
        )
    if 500 <= status < 600:
        return UpdateError(
            f"Сервер GitHub временно недоступен (код {status}). Повторите попытку позже."
        )
    return UpdateError(f"GitHub вернул ошибку {status}." + (f" {detail}" if detail else ""))


def _get_release(timeout: Any = DEFAULT_CHECK_TIMEOUT) -> dict[str, Any]:
    try:
        response = requests.get(LATEST_RELEASE_URL, headers=_github_headers(), timeout=timeout)
    except requests.exceptions.Timeout as exc:
        raise UpdateError(
            "GitHub не ответил вовремя при проверке обновлений. Проверьте подключение "
            "к интернету и повторите позже."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise UpdateError(
            "Не удалось подключиться к GitHub для проверки обновлений. Проверьте "
            "подключение к интернету."
        ) from exc
    status = _status_code(response)
    if status != 200:
        raise _github_status_error(status, response)
    data = _response_json(response)
    if not isinstance(data, Mapping):
        raise UpdateError("GitHub вернул неожиданный ответ при проверке обновлений.")
    return dict(data)


# ---------------------------------------------------------------------------
# Ассеты, контрольные суммы
# ---------------------------------------------------------------------------


def _is_safe_installer_name(name: str) -> bool:
    """Имя файла установщика без путей, ``..``, дисков и управляющих символов."""
    if not name or not isinstance(name, str) or len(name) > 220:
        return False
    if "/" in name or "\\" in name or ".." in name or ":" in name or "\x00" in name:
        return False
    if any(ord(char) < 32 for char in name):
        return False
    lower = name.lower()
    return lower.startswith(INSTALLER_PREFIX.lower()) and lower.endswith(INSTALLER_SUFFIX)


def _is_safe_download_name(name: str) -> bool:
    """Имя для сохранения: только базовое имя .exe, без путей и ``..``."""
    if not name or not isinstance(name, str) or len(name) > 220:
        return False
    if "/" in name or "\\" in name or ".." in name or ":" in name or "\x00" in name:
        return False
    if any(ord(char) < 32 for char in name):
        return False
    return name.lower().endswith(".exe") and name not in (".exe",)


def _asset_url(asset: Mapping[str, Any]) -> str | None:
    for key in ("browser_download_url", "url"):
        value = asset.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _find_installer_asset(assets: list[Any], latest: str) -> Mapping[str, Any] | None:
    """Выбрать установщик VertCut-Setup-*.exe; точное имя версии — приоритет."""
    safe_assets: list[Mapping[str, Any]] = []
    for asset in assets:
        if not isinstance(asset, Mapping):
            continue
        name = asset.get("name")
        if isinstance(name, str) and _is_safe_installer_name(name):
            safe_assets.append(asset)
    if not safe_assets:
        return None
    expected = f"{INSTALLER_PREFIX}{latest}{INSTALLER_SUFFIX}"
    for asset in safe_assets:
        if str(asset.get("name", "")).lower() == expected.lower():
            return asset
    return safe_assets[0]


def _find_checksums_asset(assets: list[Any]) -> Mapping[str, Any] | None:
    for asset in assets:
        if not isinstance(asset, Mapping):
            continue
        name = asset.get("name")
        if (
            isinstance(name, str)
            and name.lower() == CHECKSUMS_NAME.lower()
            and "/" not in name
            and "\\" not in name
            and ".." not in name
        ):
            return asset
    return None


def _parse_sha256(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :].strip()
    if _SHA256_RE.fullmatch(text):
        return text
    return None


def _parse_checksums(text: str, asset_name: str) -> str | None:
    """Найти SHA-256 для asset_name в SHA256SUMS.txt (два распространённых формата)."""
    wanted = asset_name.strip().lower()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip().lstrip("\ufeff").strip()
        if not line or line.startswith("#"):
            continue
        match = _SHA256SUMS_LINE_RE.match(line)
        if match:
            digest = match.group(1).lower()
            name = match.group(2).strip().strip('"').strip("'")
            name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
            if name == wanted:
                return digest
            continue
        match = _SHA256SUMS_ALT_RE.match(line)
        if match:
            name = match.group(1).strip().strip('"').strip("'")
            name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
            if name == wanted:
                return match.group(2).lower()
    return None


def _fetch_checksums_text(url: str, timeout: Any) -> str:
    try:
        response = requests.get(url, headers=_download_headers(), timeout=timeout)
    except requests.exceptions.Timeout as exc:
        raise UpdateError("Не удалось загрузить SHA256SUMS.txt: GitHub не ответил вовремя.") from exc
    except requests.exceptions.RequestException as exc:
        raise UpdateError(
            "Не удалось загрузить SHA256SUMS.txt: нет соединения с GitHub."
        ) from exc
    status = _status_code(response)
    if status != 200:
        raise UpdateError(f"Не удалось загрузить SHA256SUMS.txt (код {status}).")
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text:
        content = getattr(response, "content", b"")
        if isinstance(content, (bytes, bytearray)):
            try:
                text = bytes(content).decode("utf-8-sig", errors="replace")
            except Exception:
                text = ""
        else:
            text = ""
    if not isinstance(text, str):
        text = ""
    if len(text.encode("utf-8", errors="ignore")) > MAX_CHECKSUMS_BYTES:
        raise UpdateError("Файл SHA256SUMS.txt слишком большой и выглядит подозрительно.")
    return text


def _sha256_from_sums(url: str, asset_name: str, timeout: Any) -> str:
    text = _fetch_checksums_text(url, timeout)
    digest = _parse_checksums(text, asset_name)
    if not digest:
        raise UpdateError(
            f"В SHA256SUMS.txt не найдена контрольная сумма SHA-256 для {asset_name}."
        )
    return digest


# ---------------------------------------------------------------------------
# check_for_update
# ---------------------------------------------------------------------------


def check_for_update(current: str = APP_VERSION, timeout: float = DEFAULT_CHECK_TIMEOUT) -> dict[str, Any]:
    """Проверить последний релиз на GitHub и вернуть сведения об обновлении.

    Возвращаемый словарь всегда содержит ключи ``update_available``,
    ``current``, ``latest``, ``notes``, ``html_url``, ``asset_name``,
    ``asset_url``, ``asset_size``, ``sha256``, ``sha256_source`` и
    ``checksums_url``. ``sha256`` берётся из поля ``digest`` ассета, а если его
    нет — из приложенного к релизу ``SHA256SUMS.txt``. Если новая версия есть,
    но установщик отсутствует, выбрасывается :class:`UpdateError`.
    """
    current_text = _normalize_version(current)
    current_key = _version_key(current_text)
    release = _get_release(timeout=timeout)
    raw_latest = release.get("tag_name") or release.get("name") or ""
    latest = _normalize_version(raw_latest)
    if not latest:
        raise UpdateError("GitHub не сообщил версию последнего релиза.")
    latest_key = _version_key(latest)
    update_available = latest_key > current_key

    assets = release.get("assets")
    if not isinstance(assets, list):
        assets = []
    installer = _find_installer_asset(assets, latest)
    asset_name: str | None = None
    asset_url: str | None = None
    asset_size: int | None = None
    sha256: str | None = None
    sha256_source: str | None = None
    checksum_error: str | None = None

    if installer is not None:
        candidate_name = installer.get("name")
        if isinstance(candidate_name, str):
            asset_name = candidate_name
        asset_url = _asset_url(installer)
        raw_size = installer.get("size")
        try:
            if raw_size is not None and int(raw_size) > 0:
                asset_size = int(raw_size)
        except (TypeError, ValueError):
            asset_size = None
        sha256 = _parse_sha256(installer.get("digest"))
        if sha256:
            sha256_source = "digest"

    if update_available and asset_name is None:
        raise UpdateError(
            f"В релизе VertCut {latest} не найден установщик {INSTALLER_PREFIX}*.exe. "
            "Обновление пока недоступно; попробуйте позже или скачайте установщик вручную."
        )
    if update_available and not asset_url:
        raise UpdateError(
            f"В релизе VertCut {latest} у установщика {asset_name} нет ссылки для скачивания."
        )

    checksums = _find_checksums_asset(assets)
    checksums_url = _asset_url(checksums) if checksums is not None else None

    if update_available and sha256 is None and asset_name is not None and checksums_url:
        try:
            sha256 = _sha256_from_sums(checksums_url, asset_name, timeout)
            sha256_source = CHECKSUMS_NAME
        except UpdateError as exc:
            checksum_error = str(exc)
    elif update_available and sha256 is None and asset_name is not None:
        checksum_error = (
            f"В релизе нет контрольной суммы SHA-256 для {asset_name} "
            "(ни digest, ни SHA256SUMS.txt)."
        )

    html_url = release.get("html_url")
    if not isinstance(html_url, str) or not html_url.strip():
        html_url = RELEASES_PAGE
    notes = release.get("body")
    if notes is None:
        notes = ""
    elif not isinstance(notes, str):
        notes = str(notes)

    return {
        "update_available": bool(update_available),
        "current": current_text,
        "latest": latest,
        "tag_name": str(release.get("tag_name") or latest),
        "name": str(release.get("name") or f"VertCut {latest}"),
        "notes": notes,
        "html_url": html_url,
        "published_at": release.get("published_at"),
        "prerelease": bool(release.get("prerelease", False)),
        "asset_name": asset_name,
        "asset_url": asset_url,
        "asset_size": asset_size,
        "sha256": sha256,
        "sha256_source": sha256_source,
        "checksums_url": checksums_url,
        "checksum_error": checksum_error,
    }


# ---------------------------------------------------------------------------
# download_update
# ---------------------------------------------------------------------------


def _safe_remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _resolve_destination(dest: Any, asset_name: str) -> Path:
    """Куда сохранить установщик: файл или каталог (существующий/без расширения)."""
    if dest is None:
        try:
            directory = Path(cache_dir()) / "updates"
            directory.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError) as exc:
            raise UpdateError(f"Не удалось создать папку для загрузки обновления: {exc}") from exc
        return directory / asset_name

    raw = str(dest)
    try:
        target = Path(dest)
    except TypeError as exc:
        raise UpdateError("Некорректный путь для сохранения обновления.") from exc
    looks_like_directory = (
        target.is_dir()
        or raw.endswith(("/", "\\"))
        or (not target.exists() and target.suffix == "")
    )
    if looks_like_directory:
        target = target / asset_name
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UpdateError(f"Не удалось создать папку для загрузки обновления: {exc}") from exc
    if target.is_dir():
        raise UpdateError(f"Не удалось выбрать файл для сохранения: {target} — это каталог.")
    return target


def _download_asset_name(info: Mapping[str, Any], url: str) -> str:
    raw_name = info.get("asset_name")
    if not raw_name:
        url_name = unquote(Path(urlparse(url).path).name)
        # Имя из URL надёжнее, чем поле name релиза (там может быть заголовок).
        raw_name = url_name if url_name and _is_safe_download_name(url_name) else info.get("name")
    name = str(raw_name).strip() if raw_name is not None else ""
    if name and not _is_safe_download_name(name):
        raise UpdateError(
            f"Недопустимое имя файла обновления: {name!r}. Загрузка отменена."
        )
    if not name:
        name = f"{INSTALLER_PREFIX}update{INSTALLER_SUFFIX}"
    return name


def _validate_download_url(url: Any) -> str:
    if not isinstance(url, str) or not url.strip():
        raise UpdateError("В сведениях об обновлении нет ссылки на установщик.")
    text = url.strip()
    parsed = urlparse(text)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise UpdateError("Ссылка на обновление должна быть корректным http(s)-адресом.")
    return text


def download_update(
    info: Mapping[str, Any],
    dest: Any = None,
    progress: Callable[[int, int], Any] | None = None,
    timeout: Any = DEFAULT_DOWNLOAD_TIMEOUT,
) -> DownloadResult:
    """Скачать установщик обновления и проверить его целостность.

    ``info`` — словарь из :func:`check_for_update` (нужны ``asset_url``,
    ``asset_name``, ``asset_size`` и ``sha256`` либо ``checksums_url``).
    ``dest`` — путь к файлу или каталог; по умолчанию установщик кладётся в
    ``<cache_dir>/updates``. Данные пишутся в ``*.part`` и только после
    успешной проверки размера и SHA-256 атомарно переименовываются в итоговый
    файл; при любой ошибке ``.part`` удаляется, а старый файл не портится.

    ``progress(done, total)`` вызывается по мере загрузки (total может быть 0,
    если размер неизвестен). Возвращается :class:`DownloadResult` — строка с
    путём к установщику, поддерживающая также ``result["path"]``,
    ``result["sha256"]``, ``result["size"]``.
    """
    if not isinstance(info, Mapping):
        raise UpdateError(
            "Для загрузки нужны сведения об обновлении — словарь из check_for_update()."
        )
    url = _validate_download_url(
        info.get("asset_url") or info.get("download_url") or info.get("url")
    )
    asset_name = _download_asset_name(info, url)

    raw_sha = info.get("sha256")
    if raw_sha is None:
        raw_sha = info.get("asset_sha256")
    if raw_sha is None:
        raw_sha = info.get("digest")
    sha_source: str | None = None
    if raw_sha not in (None, ""):
        expected_sha = _parse_sha256(raw_sha)
        if expected_sha is None:
            raise UpdateError(
                "Некорректная контрольная сумма SHA-256 в сведениях об обновлении."
            )
        sha_source = str(info.get("sha256_source") or "info")
    else:
        raw_checksums_url = info.get("checksums_url") or info.get("sha256sums_url")
        if not raw_checksums_url:
            raise UpdateError(
                "Не удалось проверить целостность обновления: нет контрольной суммы "
                "SHA-256 (ни digest, ни SHA256SUMS.txt). Загрузка отменена."
            )
        checksums_url = _validate_download_url(raw_checksums_url)
        expected_sha = _sha256_from_sums(checksums_url, asset_name, timeout)
        sha_source = CHECKSUMS_NAME

    raw_size = info.get("asset_size")
    if raw_size is None:
        raw_size = info.get("size")
    expected_size: int | None = None
    if raw_size not in (None, ""):
        try:
            size_value = int(raw_size)
        except (TypeError, ValueError) as exc:
            raise UpdateError("Некорректный размер файла обновления.") from exc
        if size_value > 0:
            expected_size = size_value

    target = _resolve_destination(dest, asset_name)
    part = target.with_name(target.name + ".part")

    try:
        response = requests.get(
            url, headers=_download_headers(), stream=True, timeout=timeout
        )
    except requests.exceptions.Timeout as exc:
        raise UpdateError(
            "GitHub не ответил вовремя при загрузке обновления. Проверьте подключение "
            "к интернету и повторите попытку."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise UpdateError(
            "Не удалось скачать обновление: нет соединения с GitHub. Проверьте "
            "подключение к интернету."
        ) from exc

    done = 0
    hasher = hashlib.sha256()
    header_size: int | None = None
    try:
        status = _status_code(response)
        if status != 200:
            if status == 404:
                raise UpdateError(
                    "Не удалось скачать обновление: файл установщика не найден на GitHub "
                    "(код 404). Возможно, релиз был удалён."
                )
            if status in (403, 429):
                raise UpdateError(
                    f"Не удалось скачать обновление: GitHub ограничил доступ (код {status}). "
                    "Повторите попытку позже."
                )
            raise UpdateError(f"Не удалось скачать обновление: сервер вернул код {status}.")
        headers = getattr(response, "headers", {}) or {}
        try:
            raw_header_size = headers.get("Content-Length") or headers.get("content-length")
            if raw_header_size is not None:
                header_size = int(raw_header_size)
        except (TypeError, ValueError, AttributeError):
            header_size = None
        total = expected_size or header_size or 0

        with open(part, "wb") as handle:
            if progress is not None:
                progress(0, int(total))
            for chunk in response.iter_content(DOWNLOAD_CHUNK_SIZE):
                if not chunk:
                    continue
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                handle.write(chunk)
                hasher.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, int(total))
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass

        if done <= 0:
            raise UpdateError("Сервер вернул пустой файл обновления. Загрузка отменена.")
        if expected_size is not None and done != expected_size:
            raise UpdateError(
                f"Размер скачанного файла ({done} байт) не совпадает с ожидаемым "
                f"({expected_size} байт). Загрузка отменена, файл повреждён или неполон."
            )
        if expected_size is None and header_size is not None and done != header_size:
            raise UpdateError(
                f"Размер скачанного файла ({done} байт) не совпадает с заявленным "
                f"сервером ({header_size} байт). Загрузка отменена."
            )
        actual_sha = hasher.hexdigest()
        if actual_sha.lower() != expected_sha.lower():
            raise UpdateError(
                "Контрольная сумма SHA-256 скачанного файла не совпадает с ожидаемой. "
                "Файл повреждён или подменён; загрузка отменена."
            )

        os.replace(part, target)
    except UpdateError:
        _safe_remove(part)
        raise
    except requests.exceptions.RequestException as exc:
        _safe_remove(part)
        raise UpdateError(
            "Не удалось скачать обновление: соединение с GitHub прервалось. Повторите попытку."
        ) from exc
    except OSError as exc:
        _safe_remove(part)
        raise UpdateError(f"Не удалось сохранить обновление на диск: {exc}") from exc
    except BaseException:
        _safe_remove(part)
        raise
    finally:
        _close_response(response)

    details = {
        "path": str(target),
        "asset_name": asset_name,
        "size": done,
        "sha256": actual_sha.lower(),
        "sha256_source": sha_source,
        "verified": True,
        "url": url,
    }
    return DownloadResult(target, details)


# ---------------------------------------------------------------------------
# install_update
# ---------------------------------------------------------------------------


def install_update(
    path_or_info: Any,
    *,
    timeout: Any = DEFAULT_DOWNLOAD_TIMEOUT,
    progress: Callable[[int, int], Any] | None = None,
) -> subprocess.Popen:
    """Запустить установщик VertCut в тихом режиме Inno Setup.

    ``path_or_info`` — путь к скачанному ``VertCut-Setup-*.exe`` либо словарь:
    если в нём есть ``path`` (результат :func:`download_update`), берётся он;
    иначе установщик сначала скачивается по ``asset_url``. Установщик
    запускается с ``/VERYSILENT /SUPPRESSMSGBOXES /NORESTART
    /CLOSEAPPLICATIONS /FORCECLOSEAPPLICATIONS``; функция не ждёт его
    завершения и возвращает объект процесса ``subprocess.Popen``.
    """
    path: Any = None
    if isinstance(path_or_info, (str, os.PathLike)):
        path = path_or_info
    elif isinstance(path_or_info, Mapping):
        for key in ("path", "file", "local_path", "downloaded_path", "installer_path"):
            value = path_or_info.get(key)
            if value:
                path = value
                break
        if path is None:
            has_url = any(
                isinstance(path_or_info.get(key), str) and path_or_info.get(key).strip()
                for key in ("asset_url", "download_url", "url")
            )
            if not has_url:
                raise UpdateError(
                    "В сведениях об обновлении нет пути к установщику или ссылки для скачивания."
                )
            path = download_update(path_or_info, progress=progress, timeout=timeout)
    elif isinstance(getattr(path_or_info, "path", None), (str, os.PathLike)):
        path = path_or_info.path
    else:
        raise UpdateError("Укажите путь к установщику обновления или сведения об обновлении.")

    try:
        exe = Path(path).expanduser()
    except TypeError as exc:
        raise UpdateError("Некорректный путь к установщику обновления.") from exc
    if not exe.is_file():
        raise UpdateError(f"Установщик обновления не найден: {exe}")
    if exe.suffix.lower() != INSTALLER_SUFFIX:
        raise UpdateError(
            f"Файл обновления не является установщиком Windows (.exe): {exe.name}"
        )
    try:
        return subprocess.Popen([str(exe), *INSTALLER_ARGS])
    except OSError as exc:
        raise UpdateError(f"Не удалось запустить установщик обновления: {exc}") from exc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_bytes(value: int) -> str:
    number = float(max(0, value))
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if number < 1024 or unit == "ГБ":
            if unit == "Б":
                return f"{int(number)} {unit}"
            return f"{number:.1f} {unit}"
        number /= 1024
    return f"{int(value)} Б"


def _progress_printer() -> Callable[[int, int], None]:
    last_bucket = {"value": -1}

    def report(done: int, total: int) -> None:
        if total > 0:
            percent = int(done * 100 / total)
            bucket = percent // 5
            if bucket == last_bucket["value"]:
                return
            last_bucket["value"] = bucket
            print(
                f"\rСкачано {percent}% ({_format_bytes(done)} из {_format_bytes(total)})",
                end="",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(f"\rСкачано {_format_bytes(done)}", end="", file=sys.stderr, flush=True)

    return report


def main(argv: list[str] | None = None) -> int:
    """CLI: ``--check`` проверить обновление, ``--download`` скачать установщик."""
    parser = argparse.ArgumentParser(
        prog="vertcut.updater",
        description="Проверка и загрузка обновлений VertCut с GitHub Releases.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="проверить наличие новой версии")
    actions.add_argument(
        "--download", action="store_true", help="проверить и скачать установщик обновления"
    )
    parser.add_argument(
        "--current", default=APP_VERSION, help="текущая версия (по умолчанию из version.py)"
    )
    parser.add_argument("--dest", default=None, help="куда сохранить установщик")
    parser.add_argument("--json", action="store_true", help="вывести сведения в формате JSON")
    args = parser.parse_args(argv)

    if not args.check and not args.download:
        parser.print_help()
        return 0

    try:
        info = check_for_update(current=args.current)
        if args.check:
            if args.json:
                print(json.dumps(info, ensure_ascii=False, indent=2))
                return 0
            if info.get("update_available"):
                print(
                    f"Доступна новая версия VertCut: {info.get('latest')} "
                    f"(у вас {info.get('current')})."
                )
                notes = str(info.get("notes") or "").strip()
                if notes:
                    print("Что нового:")
                    print(notes)
                print(f"Подробнее: {info.get('html_url')}")
            else:
                print(f"Обновлений нет: у вас последняя версия {info.get('current')}.")
            return 0

        # --download
        if not info.get("update_available"):
            if args.json:
                print(json.dumps(info, ensure_ascii=False, indent=2))
            else:
                print(f"Обновлений нет: у вас последняя версия {info.get('current')}.")
            return 0

        callback = None if args.json else _progress_printer()
        result = download_update(info, dest=args.dest, progress=callback)
        if callback is not None:
            print(file=sys.stderr)
        if args.json:
            if isinstance(result, Mapping):
                payload = dict(result)
            elif hasattr(result, "keys") and hasattr(result, "__getitem__"):
                payload = {key: result[key] for key in result.keys()}  # type: ignore[index]
            else:
                payload = {"path": os.fspath(result)}
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"Установщик сохранён: {result}")
        return 0
    except UpdateError as exc:
        print(f"Ошибка обновления: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nЗагрузка отменена.", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
