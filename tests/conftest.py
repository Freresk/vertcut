"""Общая настройка тестов VertCut."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Тесты не должны обращаться к сети, реальному профилю пользователя или автообновлению.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("VERTCUT_NO_AUTO_UPDATE", "1")
os.environ.setdefault("VERTCUT_CONFIG_DIR", str(ROOT / "build" / "test-config"))
os.environ.setdefault("VERTCUT_CACHE_DIR", str(ROOT / "build" / "test-cache"))
