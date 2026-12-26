"""Точка входа VertCut."""
from __future__ import annotations

import logging
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from .paths import asset_path
from .theme import apply_theme
from .version import APP_NAME, APP_TITLE, APP_VERSION


def _setup_logging() -> None:
    try:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        log_dir = Path(base) / "VertoCut" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_dir / "vertcut.log", maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8")
        logging.basicConfig(level=logging.INFO, handlers=[handler], format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    except Exception:  # noqa: BLE001
        logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("VertoCut %s starting", APP_VERSION)


def _install_excepthook() -> None:
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        logging.getLogger("vertcut.crash").error(text)
        try:
            if QApplication.instance() is not None:
                QMessageBox.critical(None, "VertoCut — ошибка", f"Непредвиденная ошибка:\n\n{exc}\n\nПодробности записаны в журнал VertCut.")
        except Exception:  # noqa: BLE001
            pass
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = hook


def _set_windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Freresk.VertoCut")
    except Exception:  # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    _set_windows_app_id()
    _setup_logging()
    _install_excepthook()
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("Freresk")
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")
    icon_file = asset_path("vertcut.ico")
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))
    apply_theme(app)

    from .ui.main_window import MainWindow

    window = MainWindow()
    window.show()
    logging.getLogger(__name__).info("Window shown; screen=%s", app.primaryScreen().availableGeometry() if app.primaryScreen() else "?")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
