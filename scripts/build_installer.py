"""Собрать офлайн-установщик VertCut для Windows.

Использование (из корня репозитория):
    ..\\.python313\\python.exe -X utf8 scripts\\build_installer.py
    ..\\.python313\\python.exe -X utf8 scripts\\build_installer.py --payload-only
    ..\\.python313\\python.exe -X utf8 scripts\\build_installer.py --skip-payload

Скрипт формирует чистый payload в build/payload (без пользовательских данных),
проверяет его встроенным Python, генерирует installer/VertoCut.iss и компилирует
dist/VertCut-Setup-<версия>.exe через Inno Setup 6. Рядом пишется SHA256SUMS.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
PAYLOAD = BUILD / "payload"
DIST = ROOT / "dist"
INSTALLER_DIR = ROOT / "installer"
WORKSPACE = ROOT.parent
SOURCE_RUNTIME = Path(os.environ.get("VERTCUT_PYTHON_RUNTIME", WORKSPACE / ".python313"))
SOURCE_BINS = Path(os.environ.get("VERTCUT_SOURCE_BINS", WORKSPACE / "video-tools" / "bin"))
SOURCE_MODEL = Path(os.environ.get("VERTCUT_SOURCE_MODEL", WORKSPACE / "video-tools" / "models" / "faster-whisper-small"))
ISCC_CANDIDATES = [
    Path(r"C:\Users\PC\AppData\Local\Programs\Inno Setup 6\ISCC.exe"),
    Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
    Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
]
APP_GUID = "9C3E2A9B-6F63-4C7E-B348-2E6B2C44B0F1"

# Минимальный набор пакетов site-packages для приложения, QtMultimedia и faster-whisper.
KEEP_SITE_PACKAGES = [
    "PySide6",
    "shiboken6",
    "faster_whisper",
    "ctranslate2",
    "av",
    "av.libs",
    "numpy",
    "numpy.libs",
    "PIL",
    "tokenizers",
    "huggingface_hub",
    "hf_xet",
    "requests",
    "urllib3",
    "certifi",
    "charset_normalizer",
    "idna",
    "tqdm",
    "filelock",
    "fsspec",
    "packaging",
    "httpx",
    "httpcore",
    "h11",
    "anyio",
    "colorama",
    "click",
    "psutil",
    "pydantic",
    "pydantic_core",
    "annotated_types",
    "typing_inspection",
    "typing_extensions.py",
]
KEEP_DIST_PREFIXES = [
    "pyside6", "shiboken6", "faster_whisper", "ctranslate2", "av-", "numpy",
    "pillow", "tokenizers", "huggingface_hub", "hf_xet", "requests", "urllib3",
    "certifi", "charset_normalizer", "idna", "tqdm", "filelock", "fsspec",
    "packaging", "httpx", "httpcore", "h11", "anyio", "colorama", "click",
    "psutil", "pydantic", "annotated_types", "typing_inspection", "typing_extensions",
]
KEEP_PYSIDE_PYDS = {"QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd", "QtMultimedia.pyd", "QtNetwork.pyd", "QtSvg.pyd"}
KEEP_PYSIDE_DLLS = {
    "Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll", "Qt6Multimedia.dll", "Qt6Network.dll",
    "Qt6DBus.dll", "Qt6OpenGL.dll", "Qt6Svg.dll", "avcodec-63.dll", "avformat-63.dll",
    "avutil-61.dll", "swresample-7.dll", "swscale-10.dll", "pyside6.abi3.dll",
}
KEEP_PYSIDE_DIRS = {"platforms", "imageformats", "styles", "multimedia", "iconengines", "generic", "networkinformation"}
KEEP_PYSIDE_PLUGIN_DIRS = KEEP_PYSIDE_DIRS


def read_version() -> str:
    text = (ROOT / "src" / "vertcut" / "version.py").read_text(encoding="utf-8")
    m = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', text)
    if not m:
        raise SystemExit("Не удалось определить версию из version.py")
    return m.group(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human(size: float) -> str:
    return f"{size / 1048576:.1f} МБ"


def list_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _ignore_cache(directory: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".pytest_cache") or n.endswith((".pyc", ".pyo"))}


def copy_runtime(dst: Path) -> None:
    if not SOURCE_RUNTIME.exists():
        raise SystemExit(f"Не найден встроенный Python: {SOURCE_RUNTIME}")
    print("Копирую Python runtime…", flush=True)
    dst.mkdir(parents=True, exist_ok=True)

    def ignore_top(directory: str, names: list[str]) -> set[str]:
        d = Path(directory)
        ignored = _ignore_cache(directory, names)
        if d == SOURCE_RUNTIME:
            for n in names:
                if n in ("Scripts", "test", "tests", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv"):
                    ignored.add(n)
        elif d == SOURCE_RUNTIME / "Lib":
            for n in names:
                if n in ("site-packages", "test", "tests", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv"):
                    ignored.add(n)
        return ignored

    shutil.copytree(SOURCE_RUNTIME, dst, dirs_exist_ok=True, ignore=ignore_top)
    src_sp = SOURCE_RUNTIME / "Lib" / "site-packages"
    dst_sp = dst / "Lib" / "site-packages"
    dst_sp.mkdir(parents=True, exist_ok=True)
    for name in KEEP_SITE_PACKAGES:
        src = src_sp / name
        if not src.exists():
            raise SystemExit(f"В runtime нет обязательного пакета: {src}")
        target = dst_sp / name
        if src.is_dir():
            shutil.copytree(src, target, dirs_exist_ok=True, ignore=_ignore_cache)
        else:
            shutil.copy2(src, target)
    for entry in src_sp.iterdir():
        low = entry.name.lower()
        if entry.is_dir() and any(low.startswith(prefix) for prefix in KEEP_DIST_PREFIXES) and low.endswith(".dist-info"):
            shutil.copytree(entry, dst_sp / entry.name, dirs_exist_ok=True, ignore=_ignore_cache)
    # .pth-файлы могут ссылаться на вырезанные пакеты — не переносим их.
    for pth in dst_sp.glob("*.pth"):
        pth.unlink(missing_ok=True)
    prune_pyside(dst_sp / "PySide6")


def prune_pyside(pyside: Path) -> None:
    print("Обрезаю PySide6 до QtCore/QtGui/QtWidgets/QtMultimedia…", flush=True)
    for sub in ("resources", "translations", "qml", "metatypes", "include", "typesystems", "scripts",
                "glue", "support", "doc", "lib", "QtAsyncio", "__pycache__", "examples", "sources",
                "designer", "linguist"):
        shutil.rmtree(pyside / sub, ignore_errors=True)
    for entry in list(pyside.iterdir()):
        if entry.is_dir():
            if entry.name == "plugins":
                prune_plugins(entry)
            elif entry.name not in ("plugins",):
                shutil.rmtree(entry, ignore_errors=True)
            continue
        name = entry.name
        suffix = entry.suffix.lower()
        if suffix == ".py":
            continue
        if suffix == ".pyd":
            if name not in KEEP_PYSIDE_PYDS:
                entry.unlink(missing_ok=True)
            continue
        if suffix == ".dll":
            if name not in KEEP_PYSIDE_DLLS:
                entry.unlink(missing_ok=True)
            continue
        # .pyi, .lib, .exe, .qm, .json, .qmltypes и прочий мусор разработчика.
        entry.unlink(missing_ok=True)
    if not (pyside / "plugins").exists():
        print("  Внимание: каталог plugins не найден!", flush=True)


def prune_plugins(plugins: Path) -> None:
    for entry in list(plugins.iterdir()):
        if entry.is_dir():
            if entry.name not in KEEP_PYSIDE_PLUGIN_DIRS:
                shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise SystemExit(f"Не найден источник: {src}")
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=_ignore_cache)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def prepare_payload() -> None:
    if PAYLOAD.exists():
        print("Удаляю старый payload…", flush=True)
        shutil.rmtree(PAYLOAD)
    PAYLOAD.mkdir(parents=True)
    copy_runtime(PAYLOAD / ".python313")

    print("Копирую приложение, шрифты и документацию…", flush=True)
    copy_tree(ROOT / "src" / "vertcut", PAYLOAD / "src" / "vertcut")
    copy_tree(ROOT / "run_vertcut.py", PAYLOAD / "run_vertcut.py")
    copy_tree(ROOT / "assets", PAYLOAD / "assets")
    for doc in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.txt"):
        if (ROOT / doc).exists():
            copy_tree(ROOT / doc, PAYLOAD / doc)
    docs_src = ROOT / "docs"
    if docs_src.exists():
        shutil.copytree(docs_src, PAYLOAD / "docs", dirs_exist_ok=True, ignore=_ignore_cache)

    print("Копирую ffmpeg / ffprobe…", flush=True)
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        src = SOURCE_BINS / exe
        if not src.exists():
            raise SystemExit(f"Не найден {src}")
        copy_tree(src, PAYLOAD / "vendor" / "bin" / exe)

    print("Копирую модель faster-whisper-small (~485 МБ)…", flush=True)
    if not SOURCE_MODEL.exists():
        raise SystemExit(f"Не найдена модель: {SOURCE_MODEL}")
    copy_tree(SOURCE_MODEL, PAYLOAD / "models" / "faster-whisper-small")
    for cache_name in ("__pycache__",):
        shutil.rmtree(PAYLOAD / "models" / "faster-whisper-small" / cache_name, ignore_errors=True)

    # Контрольный список файлов (без пользовательских данных, очередей и логов).
    files = []
    for p in PAYLOAD.rglob("*"):
        if p.is_file():
            files.append({"path": p.relative_to(PAYLOAD).as_posix(), "size": p.stat().st_size})
    manifest = {"version": read_version(), "files_count": len(files), "size_bytes": sum(f["size"] for f in files)}
    (BUILD / "payload_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Payload готов: {len(files)} файлов, {human(manifest['size_bytes'])}", flush=True)
    # Запрещаем случайно захватить пользовательские настройки/ключи/проекты.
    forbidden = ("config.json", "gui_settings.json", "ai_settings.json")
    for p in PAYLOAD.rglob("*"):
        if p.is_file() and p.name in forbidden and "models" not in p.relative_to(PAYLOAD).parts:
            raise SystemExit(f"В payload попал пользовательский файл: {p}")


def verify_runtime() -> None:
    py = PAYLOAD / ".python313" / "python.exe"
    if not py.exists():
        raise SystemExit("В payload нет .python313/python.exe")
    code = (
        "import os, sys, json\n"
        "payload = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if False else None\n"
        "sys.path.insert(0, os.path.abspath('src'))\n"
        "os.environ['QT_QPA_PLATFORM']='offscreen'\n"
        "os.environ['VERTCUT_NO_AUTO_UPDATE']='1'\n"
        "os.environ['VERTCUT_CONFIG_DIR']=os.path.abspath('build-self-config')\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from PySide6.QtMultimedia import QMediaDevices, QAudioSource, QAudioFormat\n"
        "from PySide6.QtGui import QFontDatabase\n"
        "app = QApplication([])\n"
        "from vertcut.theme import apply_theme\n"
        "apply_theme(app)\n"
        "from vertcut.ui.main_window import MainWindow\n"
        "w = MainWindow(); w.show(); app.processEvents()\n"
        "print('VERIFY_OK', w.width(), len(QMediaDevices.audioInputs()), len(QFontDatabase.families()))\n"
        "from vertcut.recorder import AudioRecorder\n"
        "r = AudioRecorder(w); print('RECORDER', bool(r.device_name()))\n"
        "from vertcut import media, subtitles, ai, updater\n"
        "print('IMPORTS_OK', media.probe_media, subtitles.transcribe_clip.__name__, hasattr(ai,'choose_moments'), hasattr(updater,'check_for_update'))\n"
        "w.close(); app.processEvents()\n"
    )
    print("Проверяю собранный runtime (offscreen)…", flush=True)
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["VERTCUT_NO_AUTO_UPDATE"] = "1"
    env["VERTCUT_CONFIG_DIR"] = str(BUILD / "verify-config")
    env["VERTCUT_CACHE_DIR"] = str(BUILD / "verify-cache")
    proc = subprocess.run([str(py), "-X", "utf8", "-c", code], cwd=PAYLOAD, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    print(proc.stdout[-2500:], flush=True)
    if proc.returncode != 0 or "VERIFY_OK" not in proc.stdout or "IMPORTS_OK" not in proc.stdout:
        print(proc.stderr[-4000:], flush=True)
        raise SystemExit("Проверка runtime не прошла")
    print("Runtime проверен: окно, QtMultimedia, faster-whisper, ffprobe-обвязка доступны.", flush=True)


def find_iscc() -> Path:
    env_iscc = os.environ.get("ISCC", "").strip().strip('"')
    candidates = ([Path(env_iscc)] if env_iscc else []) + ISCC_CANDIDATES
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit("Не найден ISCC.exe (Inno Setup 6). Установите Inno Setup 6 или задайте переменную ISCC.")


def make_iss(version: str, output_exe: str) -> Path:
    INSTALLER_DIR.mkdir(parents=True, exist_ok=True)
    payload = str(PAYLOAD)
    icon = str(PAYLOAD / "assets" / "vertcut.ico")
    license_file = str(PAYLOAD / "LICENSE")
    version4 = f"{version}.0"
    app_id_iss = "{{" + APP_GUID + "}"
    iss = f'''; Сгенерировано scripts/build_installer.py — не редактировать вручную.
#define MyAppName "VertoCut"
#define MyAppVersion "{version}"
#define MyAppPublisher "Freresk"
#define MyAppURL "https://github.com/Freresk/vertcut"
#define MyAppExeName "run_vertcut.py"

[Setup]
AppId={app_id_iss}
AppName={{#MyAppName}}
AppVersion={{#MyAppVersion}}
AppVerName={{#MyAppName}} {{#MyAppVersion}}
AppPublisher={{#MyAppPublisher}}
AppPublisherURL={{#MyAppURL}}
AppSupportURL={{#MyAppURL}}/issues
AppUpdatesURL={{#MyAppURL}}/releases
VersionInfoVersion={version4}
VersionInfoProductName={{#MyAppName}}
VersionInfoCompany={{#MyAppPublisher}}
VersionInfoDescription=VertoCut — монтаж вертикальных видео для TikTok и Shorts
DefaultDirName={{localappdata}}\\Programs\\VertoCut
DefaultGroupName={{#MyAppName}}
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={DIST}
OutputBaseFilename={output_exe}
SetupIconFile={icon}
UninstallDisplayIcon={{app}}\\assets\\vertcut.ico
LicenseFile={license_file}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern dynamic
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=yes
RestartApplications=no
UsePreviousAppDir=yes
AllowNoIcons=yes
ArchiveExtraction=full

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\\Russian.isl"

[Files]
Source: "{payload}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{{group}}\\VertoCut"; Filename: "{{app}}\\.python313\\pythonw.exe"; Parameters: "-X utf8 ""{{app}}\\run_vertcut.py"""; WorkingDir: "{{app}}"; IconFilename: "{{app}}\\assets\\vertcut.ico"; Comment: "Монтаж вертикальных видео"
Name: "{{group}}\\Удалить VertoCut"; Filename: "{{uninstallexe}}"
Name: "{{userdesktop}}\\VertoCut"; Filename: "{{app}}\\.python313\\pythonw.exe"; Parameters: "-X utf8 ""{{app}}\\run_vertcut.py"""; WorkingDir: "{{app}}"; IconFilename: "{{app}}\\assets\\vertcut.ico"; Comment: "Монтаж вертикальных видео"

[Run]
Filename: "{{app}}\\.python313\\pythonw.exe"; Parameters: "-X utf8 ""{{app}}\\run_vertcut.py"""; WorkingDir: "{{app}}"; Description: "Запустить VertoCut"; Flags: nowait

[UninstallDelete]
Type: filesandordirs; Name: "{{app}}\\build-self-config"
'''
    path = INSTALLER_DIR / "VertCut.iss"
    path.write_text(iss, encoding="utf-8-sig")
    return path


def compile_installer(version: str) -> Path:
    iscc = find_iscc()
    output_exe = f"VertCut-Setup-{version}"
    DIST.mkdir(parents=True, exist_ok=True)
    iss = make_iss(version, output_exe)
    setup = DIST / f"{output_exe}.exe"
    if setup.exists():
        setup.unlink()
    print(f"Компилирую установщик через {iscc}…", flush=True)
    t0 = time.time()
    proc = subprocess.run([str(iscc), "/Qp", str(iss)], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    print(proc.stdout[-3000:], flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-3000:], flush=True)
        raise SystemExit(f"ISCC завершился с кодом {proc.returncode}")
    if not setup.exists():
        raise SystemExit(f"Установщик не найден: {setup}")
    print(f"Установщик готов за {time.time() - t0:.0f} с: {setup.name} ({human(setup.stat().st_size)})", flush=True)
    digest = sha256_file(setup)
    sums = DIST / "SHA256SUMS.txt"
    sums.write_text(f"{digest}  {setup.name}\n", encoding="ascii")
    print(f"SHA-256: {digest}", flush=True)
    print(f"Контрольная сумма: {sums}", flush=True)
    return setup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Сборка установщика VertCut")
    parser.add_argument("--skip-payload", action="store_true", help="не пересобирать build/payload")
    parser.add_argument("--payload-only", action="store_true", help="только собрать и проверить payload")
    parser.add_argument("--no-verify", action="store_true", help="не запускать проверку runtime")
    args = parser.parse_args(argv)
    version = read_version()
    print(f"VertoCut {version}: сборка", flush=True)
    if not args.skip_payload:
        prepare_payload()
    elif not PAYLOAD.exists():
        raise SystemExit("Нет build/payload — запустите без --skip-payload.")
    if not args.no_verify:
        verify_runtime()
    if args.payload_only:
        return 0
    setup = compile_installer(version)
    print("Готово.", setup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
