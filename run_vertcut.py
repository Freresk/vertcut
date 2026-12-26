"""Запуск VertCut из исходников или из установленной копии."""
from __future__ import annotations

import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    root = Path(__file__).resolve().parent
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    # Установленная копия кладёт .python313 и vendor рядом с этим файлом.
    vendor = root / "vendor" / "bin"
    if vendor.exists():
        os_path = __import__("os").environ.get("PATH", "")
        if str(vendor) not in os_path.split(__import__("os").pathsep):
            __import__("os").environ["PATH"] = str(vendor) + __import__("os").pathsep + os_path

from vertcut.app import main

if __name__ == "__main__":
    raise SystemExit(main())
