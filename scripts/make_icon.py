"""Нарисовать иконку VertCut (V + кнопка play) в нескольких размерах.

Запуск: ..\\.python313\\python.exe scripts\\make_icon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "vertcut.ico"
PNG_OUT = ROOT / "assets" / "vertcut-icon.png"


def draw_icon(size: int = 512) -> Image.Image:
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Тёмный скруглённый квадрат с лёгким градиентом.
    r = int(s * 0.22)
    for y in range(s):
        t = y / max(1, s - 1)
        c0 = (int(13 + 12 * t), int(18 + 17 * t), int(32 + 26 * t), 255)
        d.line([(0, y), (s, y)], fill=c0)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=r, fill=255)
    base = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    base.paste(img, (0, 0), mask)
    img = base
    d = ImageDraw.Draw(img)

    # Жёлтая «лента» V.
    yellow = (255, 224, 74, 255)
    w = int(s * 0.135)
    left_top = (int(s * 0.205), int(s * 0.235))
    left_bottom = (int(s * 0.39), int(s * 0.77))
    right_bottom = (int(s * 0.61), int(s * 0.77))
    right_top = (int(s * 0.795), int(s * 0.235))
    d.line([left_top, left_bottom, right_bottom, right_top], fill=yellow, width=w, joint="curve")
    for p in (left_top, right_top):
        rad = w // 2
        d.ellipse([p[0] - rad, p[1] - rad, p[0] + rad, p[1] + rad], fill=yellow)
    for p in (left_bottom, right_bottom):
        rad = w // 2
        d.ellipse([p[0] - rad, p[1] - rad, p[0] + rad, p[1] + rad], fill=yellow)
    # Внутри V — розовая кнопка play.
    cx, cy = int(s * 0.5), int(s * 0.52)
    rad = int(s * 0.145)
    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(255, 107, 154, 255))
    tri = [(cx - rad * 0.28, cy - rad * 0.48), (cx - rad * 0.28, cy + rad * 0.48), (cx + rad * 0.55, cy)]
    d.polygon(tri, fill=(17, 22, 34, 255))
    # Маленькие «штрихи монтажа» справа внизу.
    d.line([(int(s * 0.73), int(s * 0.72)), (int(s * 0.83), int(s * 0.82))], fill=(255, 255, 255, 120), width=int(s * 0.024))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    sizes = [256, 128, 64, 48, 32, 24, 16]
    big = draw_icon(512)
    big.save(PNG_OUT)
    icons = [big.resize((sz, sz), Image.Resampling.LANCZOS) for sz in sizes]
    icons[0].save(OUT, format="ICO", sizes=[(sz, sz) for sz in sizes], append_images=icons[1:])
    # Для ярлыка/установщика рядом с ico можно использовать png.
    draw_icon(256).save(ROOT / "assets" / "vertcut-256.png")
    print("Wrote", OUT, PNG_OUT)


if __name__ == "__main__":
    main()
