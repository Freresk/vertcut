"""Тесты обновлений VertCut. GitHub API и загрузка подменены monkeypatch."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import requests

# Встроенный Python из .python313 использует python313._pth и игнорирует
# PYTHONPATH, поэтому добавляем src сами — тест запускается и без настройки.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vertcut import updater, version
from vertcut.updater import UpdateError, check_for_update, download_update, install_update

OWNER = "Freresk"
REPO = "vertcut"
LATEST = "99.2.0"
TAG = f"v{LATEST}"
INSTALLER_NAME = f"VertCut-Setup-{LATEST}.exe"
RELEASES_URL = f"https://api.github.com/repos/{OWNER}/{REPO}/releases/latest"
INSTALLER_URL = (
    f"https://github.com/{OWNER}/{REPO}/releases/download/{TAG}/{INSTALLER_NAME}"
)
SUMS_URL = (
    f"https://github.com/{OWNER}/{REPO}/releases/download/{TAG}/SHA256SUMS.txt"
)
RELEASES_HTML = f"https://github.com/{OWNER}/{REPO}/releases/tag/{TAG}"
BODY = "Что нового:\n- Ускорена ИИ-нарезка.\n- Исправлены мелкие ошибки."
DATA = b"MZ" + bytes(range(256)) * 24
SHA = hashlib.sha256(DATA).hexdigest()
PART_SUFFIX = ".part"

_UNSET = object()


# ---------------------------------------------------------------------------
# Вспомогательные объекты
# ---------------------------------------------------------------------------


class FakeResponse:
    """Минимальная замена requests.Response для API, SUMS и потоковой загрузки."""

    def __init__(
        self,
        status_code: int = 200,
        payload: object = _UNSET,
        *,
        text: str | None = None,
        content: bytes = b"",
        headers: dict | None = None,
        chunks: list[bytes] | None = None,
        chunk_error: BaseException | None = None,
    ):
        self.status_code = status_code
        self._payload = payload
        if text is not None:
            self._text = text
        elif payload is _UNSET:
            self._text = ""
        else:
            self._text = json.dumps(payload, ensure_ascii=False)
        self.content = content
        self.headers = dict(headers or {})
        if chunks is not None:
            self._chunks = list(chunks)
        elif content:
            self._chunks = [content]
        else:
            self._chunks = []
        self._chunk_error = chunk_error
        self.closed = False

    @property
    def text(self) -> str:
        return self._text

    def json(self):
        if self._payload is _UNSET:
            raise ValueError("В ответе нет JSON")
        return self._payload

    def iter_content(self, chunk_size: int = 1):
        for chunk in self._chunks:
            yield chunk
        if self._chunk_error is not None:
            raise self._chunk_error

    def close(self) -> None:
        self.closed = True


class FakeGet:
    """Подменяет requests.get: отдаёт заранее заданные ответы по URL."""

    def __init__(self, routes: dict):
        self.routes = dict(routes)
        self.calls: list[dict] = []

    def __call__(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if url not in self.routes:
            raise AssertionError(f"Неожиданный GET-запрос в тесте: {url}")
        response = self.routes[url]
        if isinstance(response, BaseException):
            raise response
        return response


def use_get(monkeypatch, routes: dict) -> FakeGet:
    fake = FakeGet(routes)
    monkeypatch.setattr(updater.requests, "get", fake)
    return fake


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Ни один тест не должен случайно обратиться к настоящему GitHub."""

    def blocked(*args, **kwargs):
        raise AssertionError("Тест попытался выполнить реальный HTTP-запрос")

    monkeypatch.setattr(updater.requests, "get", blocked)
    monkeypatch.setattr(updater.requests, "post", blocked)


def make_asset(
    *,
    name: str | None = None,
    url: str | None = None,
    size: int | None = None,
    digest: str | None = None,
) -> dict:
    asset = {
        "name": name if name is not None else INSTALLER_NAME,
        "browser_download_url": url if url is not None else INSTALLER_URL,
        "size": len(DATA) if size is None else size,
    }
    if digest is not None:
        asset["digest"] = digest
    return asset


def sums_asset() -> dict:
    return {"name": "SHA256SUMS.txt", "browser_download_url": SUMS_URL, "size": 128}


def make_release(
    *,
    tag: str = TAG,
    assets: list | None = None,
    body: str = BODY,
    name: str | None = None,
    html_url: str = RELEASES_HTML,
    **extra,
) -> dict:
    release = {
        "tag_name": tag,
        "name": name if name is not None else f"VertCut {tag.lstrip('vV')}",
        "body": body,
        "html_url": html_url,
        "published_at": "2026-01-02T10:00:00Z",
        "draft": False,
        "prerelease": False,
        "assets": list(assets or []),
    }
    release.update(extra)
    return release


def make_info(**overrides) -> dict:
    info = {
        "update_available": True,
        "current": "1.0.0",
        "latest": LATEST,
        "name": f"VertCut {LATEST}",
        "notes": BODY,
        "html_url": RELEASES_HTML,
        "asset_name": INSTALLER_NAME,
        "asset_url": INSTALLER_URL,
        "asset_size": len(DATA),
        "sha256": SHA,
        "sha256_source": "digest",
        "checksums_url": None,
        "checksum_error": None,
    }
    info.update(overrides)
    return info


def asset_response(**kwargs) -> FakeResponse:
    options = {"content": DATA, "headers": {"Content-Length": str(len(DATA))}}
    options.update(kwargs)
    return FakeResponse(200, **options)


# ---------------------------------------------------------------------------
# Константы и версии
# ---------------------------------------------------------------------------


def test_public_constants_come_from_version():
    assert updater.GITHUB_OWNER == version.GITHUB_OWNER == "Freresk"
    assert updater.GITHUB_REPO == version.GITHUB_REPO == "vertcut"
    assert updater.APP_VERSION == version.APP_VERSION
    assert updater.LATEST_RELEASE_URL == RELEASES_URL
    assert updater.INSTALLER_ARGS == (
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CLOSEAPPLICATIONS",
        "/FORCECLOSEAPPLICATIONS",
    )
    assert updater.is_newer_version("1.10.0", "1.9.0") is True
    assert updater.is_newer_version("v1.0.0", "1.0") is False


def test_default_check_returns_asset_digest_without_fetching_sums(monkeypatch):
    release = make_release(assets=[make_asset(digest="sha256:" + SHA), sums_asset()])
    fake = use_get(
        monkeypatch,
        {
            RELEASES_URL: FakeResponse(200, release),
            SUMS_URL: FakeResponse(text=f"{SHA}  {INSTALLER_NAME}\n"),
        },
    )
    info = check_for_update()
    assert info["update_available"] is True
    assert info["current"] == version.APP_VERSION
    assert info["latest"] == LATEST
    assert info["notes"] == BODY
    assert info["html_url"] == RELEASES_HTML
    assert info["asset_name"] == INSTALLER_NAME
    assert info["asset_url"] == INSTALLER_URL
    assert info["asset_size"] == len(DATA)
    assert info["sha256"] == SHA
    assert info["sha256_source"] == "digest"
    assert info["checksums_url"] == SUMS_URL
    assert info["checksum_error"] is None
    assert info["tag_name"] == TAG
    assert info["prerelease"] is False

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"] == RELEASES_URL
    assert call["timeout"] == 15
    assert call["headers"]["Accept"] == "application/vnd.github+json"
    assert call["headers"]["User-Agent"] == updater.USER_AGENT
    assert "Authorization" not in call["headers"]
    assert "stream" not in call


def test_check_for_update_passes_custom_timeout(monkeypatch):
    release = make_release(assets=[make_asset(digest="sha256:" + SHA)])
    fake = use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, release)})
    check_for_update(current="1.0.0", timeout=7)
    assert fake.calls[0]["timeout"] == 7


@pytest.mark.parametrize(
    ("current", "tag", "expected"),
    [
        ("1.9.0", "v1.10.0", True),
        ("1.0.0", "1.0.1", True),
        ("1.0.0", "v1.0.0.1", True),
        ("1.0.0", "v1.1.0-beta.1", True),
        ("2.0.0", "v1.9.9", False),
        ("1.0.0", "v1.0.0", False),
        ("1.0.0", "v1.0", False),
        ("2.0", "2.0.0", False),
        ("1.0.0", "v0.9.9", False),
        ("1.0.0", "v1.0.0-rc1", False),
    ],
)
def test_check_for_update_compares_versions(monkeypatch, current, tag, expected):
    tag_version = tag.lstrip("vV")
    assets: list = []
    if expected:
        assets.append(
            make_asset(
                name=f"VertCut-Setup-{tag_version}.exe",
                url=f"https://example.test/VertCut-Setup-{tag_version}.exe",
                digest="sha256:" + SHA,
            )
        )
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, make_release(tag=tag, assets=assets))})
    info = check_for_update(current=current)
    assert info["update_available"] is expected
    assert info["latest"] == tag_version
    if not expected:
        # У старого/текущего релиза может не быть ассета — это не ошибка.
        assert info["asset_name"] is None
        assert info["sha256"] is None


def test_check_for_update_missing_version_raises(monkeypatch):
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, {"assets": []})})
    with pytest.raises(UpdateError, match="не сообщил версию"):
        check_for_update(current="1.0.0")


def test_check_for_update_invalid_current_raises_without_network(monkeypatch):
    fake = use_get(monkeypatch, {})
    with pytest.raises(UpdateError, match="разобрать версию"):
        check_for_update(current="unknown")
    assert fake.calls == []


# ---------------------------------------------------------------------------
# check_for_update: SHA256SUMS.txt, отсутствие ассета, ошибки
# ---------------------------------------------------------------------------


def test_check_for_update_reads_sha256sums_when_digest_missing(monkeypatch):
    sums_text = f"{'a' * 64}  VertCut-Setup-old.exe\n{SHA} *{INSTALLER_NAME}\n"
    assets = [make_asset(), sums_asset()]
    fake = use_get(
        monkeypatch,
        {
            RELEASES_URL: FakeResponse(200, make_release(assets=assets)),
            SUMS_URL: FakeResponse(text=sums_text),
        },
    )
    info = check_for_update()
    assert info["sha256"] == SHA
    assert info["sha256_source"] == "SHA256SUMS.txt"
    assert info["checksums_url"] == SUMS_URL
    assert info["checksum_error"] is None
    assert [c["url"] for c in fake.calls] == [RELEASES_URL, SUMS_URL]
    assert fake.calls[1]["timeout"] == 15
    assert fake.calls[1]["headers"]["Accept"] == "application/octet-stream"


def test_check_for_update_parses_openssl_style_checksums(monkeypatch):
    sums_text = f"SHA256 ({INSTALLER_NAME}) = {SHA.upper()}\n"
    assets = [make_asset(), sums_asset()]
    use_get(
        monkeypatch,
        {
            RELEASES_URL: FakeResponse(200, make_release(assets=assets)),
            SUMS_URL: FakeResponse(text=sums_text),
        },
    )
    info = check_for_update()
    assert info["sha256"] == SHA
    assert info["sha256_source"] == "SHA256SUMS.txt"


def test_check_for_update_missing_installer_asset_raises(monkeypatch):
    release = make_release(
        assets=[
            {
                "name": "VertCut-Portable.zip",
                "browser_download_url": "https://example.test/portable.zip",
                "size": 10,
            },
            sums_asset(),
        ]
    )
    fake = use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, release)})
    with pytest.raises(UpdateError, match="установщик"):
        check_for_update()
    # До SHA256SUMS.txt дело не дошло: установщика нет.
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "bad_name",
    [
        "../../evil.exe",
        "VertCut-Setup-../../evil.exe",
        "..\\..\\VertCut-Setup-99.2.0.exe",
        "C:\\VertCut-Setup-99.2.0.exe",
        "sub/VertCut-Setup-99.2.0.exe",
        "VertCut-Setup-....exe",
        "VertCut-Setup-99.2.0.exe\x00.txt",
        "VertCut-Setup-99.2.0.txt",
    ],
)
def test_check_for_update_ignores_unsafe_or_foreign_asset_names(monkeypatch, bad_name):
    asset = {
        "name": bad_name,
        "browser_download_url": "https://evil.test/evil.exe",
        "size": 10,
        "digest": "sha256:" + SHA,
    }
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, make_release(assets=[asset]))})
    with pytest.raises(UpdateError, match="установщик"):
        check_for_update()


def test_check_for_update_falls_back_to_any_safe_installer_asset(monkeypatch):
    release = make_release(
        tag="v99.3.0",
        assets=[
            {"name": "notes.txt", "browser_download_url": "https://example.test/notes.txt", "size": 5},
            make_asset(
                name="VertCut-Setup-1.0.0.exe",
                url="https://example.test/VertCut-Setup-1.0.0.exe",
                digest="sha256:" + SHA,
            ),
        ],
    )
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, release)})
    info = check_for_update(current="1.0.0")
    assert info["update_available"] is True
    assert info["latest"] == "99.3.0"
    assert info["asset_name"] == "VertCut-Setup-1.0.0.exe"
    assert info["asset_url"] == "https://example.test/VertCut-Setup-1.0.0.exe"
    assert info["sha256"] == SHA


@pytest.mark.parametrize(
    ("status", "headers", "match"),
    [
        (404, {}, "не найден"),
        (403, {"X-RateLimit-Remaining": "0"}, "ограничил"),
        (403, {}, "отказал"),
        (429, {}, "ограничил"),
        (500, {}, "недоступен"),
        (502, {}, "недоступен"),
        (401, {}, "401"),
    ],
)
def test_check_for_update_http_errors(monkeypatch, status, headers, match):
    use_get(
        monkeypatch,
        {RELEASES_URL: FakeResponse(status, {"message": "GitHub error"}, headers=headers)},
    )
    with pytest.raises(UpdateError, match=match):
        check_for_update()


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (requests.exceptions.Timeout("timed out"), "вовремя"),
        (requests.exceptions.ConnectionError("no network"), "подключиться"),
        (requests.exceptions.SSLError("bad certificate"), "подключиться"),
    ],
)
def test_check_for_update_network_errors(monkeypatch, error, match):
    use_get(monkeypatch, {RELEASES_URL: error})
    with pytest.raises(UpdateError, match=match):
        check_for_update()


def test_check_for_update_malformed_json_raises(monkeypatch):
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, text="это не json")})
    with pytest.raises(UpdateError, match="не в формате JSON"):
        check_for_update()


def test_check_for_update_unexpected_payload_raises(monkeypatch):
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, ["not", "a", "dict"])})
    with pytest.raises(UpdateError, match="неожиданный ответ"):
        check_for_update()


def test_check_for_update_without_checksum_returns_info_but_download_refuses(monkeypatch, tmp_path):
    use_get(monkeypatch, {RELEASES_URL: FakeResponse(200, make_release(assets=[make_asset()]))})
    info = check_for_update()
    assert info["update_available"] is True
    assert info["sha256"] is None
    assert info["sha256_source"] is None
    assert "SHA-256" in info["checksum_error"]
    with pytest.raises(UpdateError, match="контрольн"):
        download_update(info, dest=tmp_path / "x.exe")
    assert not (tmp_path / "x.exe").exists()


def test_check_for_update_missing_sums_entry_and_download_refuses(monkeypatch, tmp_path):
    release = make_release(assets=[make_asset(), sums_asset()])
    sums_text = f"{'b' * 64}  Other-Setup.exe\n"
    fake = use_get(
        monkeypatch,
        {
            RELEASES_URL: FakeResponse(200, release),
            SUMS_URL: FakeResponse(text=sums_text),
        },
    )
    info = check_for_update()
    assert info["sha256"] is None
    assert info["update_available"] is True
    assert "не найдена" in info["checksum_error"]
    dest = tmp_path / "out.exe"
    with pytest.raises(UpdateError, match="SHA256SUMS"):
        download_update(info, dest=dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()
    # check_for_update + повторная попытка download_update, к установщику не идём.
    assert [c["url"] for c in fake.calls] == [RELEASES_URL, SUMS_URL, SUMS_URL]


def test_check_for_update_sums_download_failure_is_reported(monkeypatch, tmp_path):
    release = make_release(assets=[make_asset(), sums_asset()])
    use_get(
        monkeypatch,
        {
            RELEASES_URL: FakeResponse(200, release),
            SUMS_URL: FakeResponse(503, {"message": "down"}),
        },
    )
    info = check_for_update()
    assert info["update_available"] is True
    assert info["sha256"] is None
    assert "SHA256SUMS" in info["checksum_error"]
    with pytest.raises(UpdateError, match="SHA256SUMS"):
        download_update(info, dest=tmp_path / "x.exe")


# ---------------------------------------------------------------------------
# download_update: успешная загрузка
# ---------------------------------------------------------------------------


def test_download_update_success_progress_and_result(monkeypatch, tmp_path):
    response = asset_response(
        chunks=[DATA[:100], DATA[100:1000], DATA[1000:]],
    )
    fake = use_get(monkeypatch, {INSTALLER_URL: response})
    events: list[tuple[int, int]] = []
    dest = tmp_path / INSTALLER_NAME
    result = download_update(
        make_info(),
        dest=dest,
        progress=lambda done, total: events.append((done, total)),
        timeout=(2, 7),
    )

    assert isinstance(result, str)
    assert isinstance(result, updater.DownloadResult)
    assert result == str(dest)
    assert os.fspath(result) == str(dest)
    assert Path(result) == dest
    assert dest.read_bytes() == DATA
    part = dest.with_name(dest.name + PART_SUFFIX)
    assert not part.exists()

    # Строка-путь одновременно поддерживает словарный доступ к метаданным.
    assert result["path"] == str(dest)
    assert result["sha256"] == SHA
    assert result["size"] == len(DATA)
    assert result["verified"] is True
    assert result["sha256_source"] == "digest"
    assert result["asset_name"] == INSTALLER_NAME
    assert result.path == str(dest)
    assert result.sha256 == SHA
    assert result.size == len(DATA)
    assert result.exists() is True
    assert result.name == INSTALLER_NAME
    assert result.parent == tmp_path
    assert result.get("sha256") == SHA
    assert "sha256" in result and "no-such-key" not in result
    assert dict(result)["path"] == str(dest)
    assert json.loads(json.dumps(result)) == str(dest)

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"] == INSTALLER_URL
    assert call["stream"] is True
    assert call["timeout"] == (2, 7)
    assert call["headers"]["Accept"] == "application/octet-stream"
    assert call["headers"]["User-Agent"] == updater.USER_AGENT

    assert events[0] == (0, len(DATA))
    assert events[-1] == (len(DATA), len(DATA))
    assert all(total == len(DATA) for _, total in events)
    assert [done for done, _ in events] == sorted(done for done, _ in events)
    assert len(events) >= 4
    assert response.closed is True


def test_download_update_default_destination_uses_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(updater, "cache_dir", lambda: tmp_path)
    use_get(monkeypatch, {INSTALLER_URL: asset_response()})
    result = download_update(make_info())
    expected = tmp_path / "updates" / INSTALLER_NAME
    assert Path(result) == expected
    assert expected.read_bytes() == DATA
    assert not expected.with_name(expected.name + PART_SUFFIX).exists()


def test_download_update_dest_directory_custom_file_and_url_name(monkeypatch, tmp_path):
    fake = use_get(monkeypatch, {INSTALLER_URL: asset_response()})

    new_dir = tmp_path / "downloads"
    first = download_update(make_info(), dest=new_dir)
    assert Path(first) == new_dir / INSTALLER_NAME
    assert (new_dir / INSTALLER_NAME).read_bytes() == DATA

    second = download_update(make_info(), dest=tmp_path)
    assert Path(second) == tmp_path / INSTALLER_NAME

    custom = tmp_path / "my-update.exe"
    third = download_update(make_info(), dest=custom)
    assert Path(third) == custom
    assert custom.read_bytes() == DATA

    info = make_info()
    info.pop("asset_name")
    info.pop("name")
    fourth = download_update(info, dest=tmp_path / "derived")
    assert Path(fourth) == tmp_path / "derived" / INSTALLER_NAME

    assert len(fake.calls) == 4


def test_download_update_unknown_size_reports_zero_total(monkeypatch, tmp_path):
    response = FakeResponse(200, content=DATA)
    use_get(monkeypatch, {INSTALLER_URL: response})
    events: list[tuple[int, int]] = []
    result = download_update(
        make_info(asset_size=None),
        dest=tmp_path / "x.exe",
        progress=lambda done, total: events.append((done, total)),
    )
    assert result["size"] == len(DATA)
    assert result["verified"] is True
    assert events[0] == (0, 0)
    assert events[-1] == (len(DATA), 0)


def test_download_update_uses_sha256sums_when_info_has_no_sha(monkeypatch, tmp_path):
    sums_text = f"{SHA}  {INSTALLER_NAME}\n"
    response = asset_response()
    fake = use_get(
        monkeypatch,
        {SUMS_URL: FakeResponse(text=sums_text), INSTALLER_URL: response},
    )
    info = make_info(sha256=None, sha256_source=None, checksums_url=SUMS_URL)
    dest = tmp_path / "x.exe"
    result = download_update(info, dest=dest)
    assert result["sha256"] == SHA
    assert result["sha256_source"] == "SHA256SUMS.txt"
    assert dest.read_bytes() == DATA
    assert [c["url"] for c in fake.calls] == [SUMS_URL, INSTALLER_URL]


# ---------------------------------------------------------------------------
# download_update: проверки целостности, ошибки, очистка .part
# ---------------------------------------------------------------------------


def test_download_update_sha_mismatch_keeps_existing_file_and_removes_part(monkeypatch, tmp_path):
    response = asset_response()
    use_get(monkeypatch, {INSTALLER_URL: response})
    dest = tmp_path / INSTALLER_NAME
    dest.write_bytes(b"previous installer")
    with pytest.raises(UpdateError, match="SHA-256"):
        download_update(make_info(sha256="0" * 64), dest=dest)
    assert dest.read_bytes() == b"previous installer"
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()
    assert response.closed is True


def test_download_update_size_mismatch_removes_part(monkeypatch, tmp_path):
    response = asset_response()
    use_get(monkeypatch, {INSTALLER_URL: response})
    dest = tmp_path / INSTALLER_NAME
    dest.write_bytes(b"previous installer")
    with pytest.raises(UpdateError, match="Размер"):
        download_update(make_info(asset_size=len(DATA) + 10), dest=dest)
    assert dest.read_bytes() == b"previous installer"
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()
    assert response.closed is True


def test_download_update_header_size_mismatch_removes_part(monkeypatch, tmp_path):
    response = asset_response(headers={"Content-Length": str(len(DATA) + 5)})
    use_get(monkeypatch, {INSTALLER_URL: response})
    dest = tmp_path / "x.exe"
    with pytest.raises(UpdateError, match="Размер"):
        download_update(make_info(asset_size=None), dest=dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()


def test_download_update_empty_file_is_rejected(monkeypatch, tmp_path):
    use_get(monkeypatch, {INSTALLER_URL: FakeResponse(200, content=b"")})
    dest = tmp_path / "x.exe"
    with pytest.raises(UpdateError, match="пустой файл"):
        download_update(
            make_info(asset_size=None, sha256=hashlib.sha256(b"").hexdigest()),
            dest=dest,
        )
    assert not dest.exists()
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()


@pytest.mark.parametrize(
    ("status", "match"),
    [(404, "не найден"), (403, "ограничил"), (500, "код 500")],
)
def test_download_update_http_errors_cleanup(monkeypatch, tmp_path, status, match):
    response = FakeResponse(status, {"message": "error"})
    use_get(monkeypatch, {INSTALLER_URL: response})
    dest = tmp_path / "x.exe"
    with pytest.raises(UpdateError, match=match):
        download_update(make_info(), dest=dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()
    assert response.closed is True


def test_download_update_initial_network_error(monkeypatch, tmp_path):
    fake = use_get(
        monkeypatch,
        {INSTALLER_URL: requests.exceptions.Timeout("timed out")},
    )
    dest = tmp_path / "x.exe"
    with pytest.raises(UpdateError, match="вовремя"):
        download_update(make_info(), dest=dest)
    assert not dest.exists()
    assert fake.calls and fake.calls[0]["stream"] is True


def test_download_update_stream_interrupted_cleans_part(monkeypatch, tmp_path):
    response = asset_response(
        chunks=[DATA[:50]],
        chunk_error=requests.exceptions.ConnectionError("обрыв"),
    )
    use_get(monkeypatch, {INSTALLER_URL: response})
    dest = tmp_path / "x.exe"
    with pytest.raises(UpdateError, match="соединение|прервалось"):
        download_update(make_info(), dest=dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()
    assert response.closed is True


def test_download_update_progress_exception_cleans_part(monkeypatch, tmp_path):
    response = asset_response()
    use_get(monkeypatch, {INSTALLER_URL: response})

    def broken_progress(done, total):
        raise RuntimeError("GUI закрыт")

    dest = tmp_path / "x.exe"
    with pytest.raises(RuntimeError, match="GUI закрыт"):
        download_update(make_info(), dest=dest, progress=broken_progress)
    assert not dest.exists()
    assert not dest.with_name(dest.name + PART_SUFFIX).exists()


def test_download_update_requires_valid_checksum(monkeypatch, tmp_path):
    fake = use_get(monkeypatch, {INSTALLER_URL: asset_response()})
    dest = tmp_path / "x.exe"

    no_checksum = make_info(sha256=None, checksums_url=None)
    with pytest.raises(UpdateError, match="контрольн"):
        download_update(no_checksum, dest=dest)

    invalid = make_info(sha256="not-a-sha256")
    with pytest.raises(UpdateError, match="Некорректная контрольная сумма"):
        download_update(invalid, dest=dest)
    assert fake.calls == []
    assert not dest.exists()


def test_download_update_requires_mapping_info(tmp_path):
    for bad in ("not-a-dict", None, 42, ["x"]):
        with pytest.raises(UpdateError, match="словарь"):
            download_update(bad, dest=tmp_path / "x.exe")


@pytest.mark.parametrize(
    "bad_name",
    [
        "../../evil.exe",
        "..\\..\\evil.exe",
        "C:\\evil.exe",
        "sub/evil.exe",
        "VertCut-Setup-..\\..\\evil.exe",
        "evil.txt",
        "VertCut-Setup-99.2.0.exe:stream",
        "bad\x00name.exe",
    ],
)
def test_download_update_rejects_path_traversal_asset_names(monkeypatch, tmp_path, bad_name):
    fake = use_get(monkeypatch, {INSTALLER_URL: asset_response()})
    dest = tmp_path / "safe" / "update.exe"
    with pytest.raises(UpdateError, match="Недопустимое имя"):
        download_update(make_info(asset_name=bad_name), dest=dest)
    assert fake.calls == []
    assert not dest.exists()
    assert not (tmp_path / "evil.exe").exists()
    assert not (tmp_path.parent / "evil.exe").exists()


@pytest.mark.parametrize(
    "url",
    [
        "file:///C:/Windows/System32/evil.exe",
        "ftp://example.test/x.exe",
        "not-a-url",
        "/local/path.exe",
        "https:///nohost.exe",
        "",
    ],
)
def test_download_update_rejects_bad_urls(monkeypatch, tmp_path, url):
    fake = use_get(monkeypatch, {INSTALLER_URL: asset_response()})
    dest = tmp_path / "x.exe"
    with pytest.raises(UpdateError, match=r"http\(s\)|ссылк"):
        download_update(make_info(asset_url=url), dest=dest)
    assert fake.calls == []
    assert not dest.exists()


# ---------------------------------------------------------------------------
# install_update
# ---------------------------------------------------------------------------


def test_install_update_launches_silent_installer(monkeypatch, tmp_path):
    exe = tmp_path / INSTALLER_NAME
    exe.write_bytes(DATA)
    calls: list[dict] = []
    sentinel = object()

    def fake_popen(args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return sentinel

    monkeypatch.setattr(updater.subprocess, "Popen", fake_popen)
    result = install_update(exe)
    assert result is sentinel
    assert len(calls) == 1
    assert calls[0]["args"] == [str(exe), *updater.INSTALLER_ARGS]
    assert calls[0]["kwargs"] == {}


def test_install_update_accepts_str_path_result_and_info(monkeypatch, tmp_path):
    exe = tmp_path / INSTALLER_NAME
    exe.write_bytes(DATA)
    calls: list[dict] = []
    sentinel = object()
    monkeypatch.setattr(
        updater.subprocess,
        "Popen",
        lambda args, **kwargs: (calls.append({"args": args, "kwargs": kwargs}), sentinel)[1],
    )
    variants = [
        str(exe),
        updater.DownloadResult(exe, {"sha256": SHA, "size": len(DATA)}),
        {"path": str(exe), "sha256": SHA},
        {"file": exe},
    ]
    for variant in variants:
        assert install_update(variant) is sentinel
    assert len(calls) == len(variants)
    for call in calls:
        assert call["args"] == [str(exe), *updater.INSTALLER_ARGS]


def test_install_update_downloads_when_info_has_no_path(monkeypatch, tmp_path):
    exe = tmp_path / INSTALLER_NAME
    exe.write_bytes(DATA)
    download_calls: list[dict] = []
    popen_calls: list[dict] = []
    sentinel = object()

    def fake_download(info, **kwargs):
        download_calls.append({"info": info, **kwargs})
        return str(exe)

    monkeypatch.setattr(updater, "download_update", fake_download)
    monkeypatch.setattr(
        updater.subprocess,
        "Popen",
        lambda args, **kwargs: (popen_calls.append({"args": args, "kwargs": kwargs}), sentinel)[1],
    )
    info = make_info()
    progress = lambda done, total: None  # noqa: E731
    assert install_update(info, progress=progress, timeout=(1, 2)) is sentinel
    assert len(download_calls) == 1
    assert download_calls[0]["info"] is info
    assert download_calls[0]["progress"] is progress
    assert download_calls[0]["timeout"] == (1, 2)
    assert len(popen_calls) == 1
    assert popen_calls[0]["args"] == [str(exe), *updater.INSTALLER_ARGS]


def test_install_update_errors_do_not_launch_installer(monkeypatch, tmp_path):
    calls: list = []
    monkeypatch.setattr(updater.subprocess, "Popen", lambda *a, **k: calls.append(1))

    with pytest.raises(UpdateError, match="не найден"):
        install_update(tmp_path / "missing.exe")

    not_exe = tmp_path / "setup.txt"
    not_exe.write_bytes(b"data")
    with pytest.raises(UpdateError, match=r"\.exe"):
        install_update(not_exe)

    with pytest.raises(UpdateError, match="нет пути"):
        install_update({"latest": LATEST, "sha256": SHA})
    with pytest.raises(UpdateError, match="Укажите путь"):
        install_update(object())
    assert calls == []


def test_install_update_wraps_popen_os_error(monkeypatch, tmp_path):
    exe = tmp_path / INSTALLER_NAME
    exe.write_bytes(DATA)

    def failing_popen(args, **kwargs):
        raise OSError("отказано в доступе")

    monkeypatch.setattr(updater.subprocess, "Popen", failing_popen)
    with pytest.raises(UpdateError, match="запустить установщик"):
        install_update(exe)


def test_full_update_flow_check_download_install(monkeypatch, tmp_path):
    release = make_release(assets=[make_asset(digest="sha256:" + SHA)])
    response = asset_response()
    fake = use_get(
        monkeypatch,
        {RELEASES_URL: FakeResponse(200, release), INSTALLER_URL: response},
    )
    popen_calls: list[dict] = []
    sentinel = object()
    monkeypatch.setattr(
        updater.subprocess,
        "Popen",
        lambda args, **kwargs: (popen_calls.append({"args": args, "kwargs": kwargs}), sentinel)[1],
    )

    info = check_for_update()
    assert info["update_available"] is True
    assert info["sha256"] == SHA
    path = download_update(info, dest=tmp_path / INSTALLER_NAME)
    assert Path(path).read_bytes() == DATA
    assert install_update(path) is sentinel
    assert popen_calls[0]["args"] == [str(tmp_path / INSTALLER_NAME), *updater.INSTALLER_ARGS]
    assert [c["url"] for c in fake.calls] == [RELEASES_URL, INSTALLER_URL]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_check_available_and_json(monkeypatch, capsys):
    info = make_info(current="1.0.0")
    monkeypatch.setattr(updater, "check_for_update", lambda current=updater.APP_VERSION: info)

    assert updater.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "Доступна новая версия" in out
    assert LATEST in out
    assert RELEASES_HTML in out
    assert "Ускорена ИИ-нарезка" in out

    assert updater.main(["--check", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["latest"] == LATEST
    assert parsed["update_available"] is True


def test_cli_check_no_update(monkeypatch, capsys):
    info = make_info(update_available=False, latest="1.0.0", current="1.0.0", notes="")
    monkeypatch.setattr(updater, "check_for_update", lambda current=updater.APP_VERSION: info)
    assert updater.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "Обновлений нет" in out
    assert "1.0.0" in out


def test_cli_download_available(monkeypatch, capsys, tmp_path):
    info = make_info()
    exe = tmp_path / INSTALLER_NAME
    exe.write_bytes(DATA)
    calls: list[dict] = []

    def fake_download(info_arg, dest=None, progress=None, timeout=None):
        calls.append({"info": info_arg, "dest": dest, "progress": progress})
        if callable(progress):
            progress(0, len(DATA))
            progress(len(DATA), len(DATA))
        return updater.DownloadResult(exe, {"sha256": SHA, "size": len(DATA)})

    monkeypatch.setattr(updater, "check_for_update", lambda current=updater.APP_VERSION: info)
    monkeypatch.setattr(updater, "download_update", fake_download)

    assert updater.main(["--download", "--dest", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "Установщик сохранён" in captured.out
    assert str(exe) in captured.out
    assert len(calls) == 1
    assert calls[0]["info"] is info
    assert calls[0]["dest"] == str(tmp_path)
    assert callable(calls[0]["progress"])

    assert updater.main(["--download", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["path"] == str(exe)
    assert parsed["sha256"] == SHA


def test_cli_download_when_no_update_does_not_download(monkeypatch, capsys):
    info = make_info(update_available=False, latest="1.0.0", current="1.0.0")
    called: list = []
    monkeypatch.setattr(updater, "check_for_update", lambda current=updater.APP_VERSION: info)
    monkeypatch.setattr(updater, "download_update", lambda *a, **k: called.append(1))
    assert updater.main(["--download"]) == 0
    out = capsys.readouterr().out
    assert "Обновлений нет" in out
    assert called == []


def test_cli_errors_return_nonzero(monkeypatch, capsys):
    def failing_check(current=updater.APP_VERSION):
        raise UpdateError("Нет соединения с GitHub")

    monkeypatch.setattr(updater, "check_for_update", failing_check)
    assert updater.main(["--check"]) == 1
    captured = capsys.readouterr()
    assert "Ошибка обновления" in captured.err
    assert "Нет соединения с GitHub" in captured.err

    info = make_info()
    monkeypatch.setattr(updater, "check_for_update", lambda current=updater.APP_VERSION: info)

    def failing_download(*args, **kwargs):
        raise UpdateError("Файл повреждён")

    monkeypatch.setattr(updater, "download_update", failing_download)
    assert updater.main(["--download"]) == 1
    captured = capsys.readouterr()
    assert "Файл повреждён" in captured.err


def test_cli_without_args_prints_help(capsys):
    assert updater.main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()
