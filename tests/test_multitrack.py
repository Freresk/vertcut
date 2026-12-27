"""Тесты многодорожечного монтажа: наложение видео (PiP) и параллельные звуковые дорожки."""
from __future__ import annotations

import array
import io
import math
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vertcut import media  # noqa: E402
from vertcut.paths import find_tool  # noqa: E402
from vertcut.project import (  # noqa: E402
    Project, add_audio, add_video, delete_clip, duplicate_clip, load_project,
    reorder_clip, save_project, split_clip, trim_clip,
)

FFMPEG = str(find_tool("ffmpeg"))


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-1500:]
    return proc


def _make_video(path: Path, color: str, seconds: float, size: str = "180x320", fps: int = 24) -> Path:
    _run([
        FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s={size}:r={fps}:d={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", "-t", f"{seconds}", str(path),
    ])
    return path


def _make_tone(path: Path, frequency: int, seconds: float = 0.3) -> Path:
    _run([
        FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=48000:duration={seconds}",
        "-ac", "2", "-c:a", "pcm_s16le", str(path),
    ])
    return path


def _make_av_video(path: Path, color: str, frequency: int, seconds: float, size: str = "180x320") -> Path:
    _run([
        FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s={size}:r=24:d={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=48000:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", "-t", f"{seconds}", str(path),
    ])
    return path


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("vertcut-multitrack")
    return {
        "base": _make_video(d / "base_red.mp4", "red", 1.6, "360x640"),
        "overlay": _make_video(d / "overlay_blue.mp4", "blue", 1.0, "180x320"),
        "tone1": _make_tone(d / "tone440.wav", 440),
        "tone2": _make_tone(d / "tone880.wav", 880),
    }


def _rms_in_window(mp4: Path, tmp_path: Path, start: float, end: float, tag: str) -> float:
    wav = media.extract_audio_track(mp4, tmp_path / f"seg_{tag}.wav", start=start, end=end)
    with wave.open(str(wav), "rb") as w:
        raw = w.readframes(w.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    if not samples:
        return 0.0
    step = max(1, len(samples) // 6000)
    chunk = samples[::step]
    return math.sqrt(sum(x * x for x in chunk) / max(1, len(chunk)))


def test_video_overlay_tracks_and_audio_tracks_layout():
    p = Project()
    v1 = add_video(p, "base1.mp4", 2.0, "База 1")
    v2 = add_video(p, "base2.mp4", 1.5, "База 2")
    ov = add_video(
        p, "overlay.mp4", 1.0, "Поверх", track=1, start=0.5,
        scale=0.5, x=0.7, y=0.3, mute_source_audio=True,
    )
    assert [v1.start, v2.start] == [pytest.approx(0.0), pytest.approx(2.0)]
    assert p.video_duration == pytest.approx(3.5)
    assert p.video_track_count == 2
    lanes = p.video_lanes()
    assert [i for i, _ in lanes] == [0, 1]
    assert [c.id for c in lanes[1][1]] == [ov.id]
    assert (ov.scale, ov.x, ov.y, ov.start, ov.mute_source_audio) == pytest.approx((0.5, 0.7, 0.3, 0.5, 1.0))

    m = add_audio(p, "music.wav", 2.0, kind="music", title="Музыка", track=0, start=0.0, captions_enabled=False)
    v = add_audio(p, "voice.wav", 1.0, kind="voice", title="Голос", track=1, start=0.75, captions_enabled=True)
    assert p.audio_track_count == 2
    assert p.audio_duration == pytest.approx(2.0)  # дорожки параллельны, не складываются
    assert p.duration == pytest.approx(3.5)
    audio_lanes = p.audio_lanes()
    assert [i for i, _ in audio_lanes] == [0, 1]
    assert p.start_of(v.id) == pytest.approx(0.75)
    assert p.start_of(m.id) == pytest.approx(0.0)
    assert p.next_video_track() == 2 and p.next_audio_track() == 2

    # Свободный таймлайн: удаление первого клипа V1 не сдвигает остальные.
    assert delete_clip(p, v1.id)
    assert [c.start for c in p.video_lanes()[0][1]] == [pytest.approx(2.0)]
    assert p.start_of(ov.id) == pytest.approx(0.5)
    assert p.start_of(v2.id) == pytest.approx(2.0)
    # Удаление аудио на A1 не двигает клип на A2.
    assert delete_clip(p, m.id)
    assert p.start_of(v.id) == pytest.approx(0.75)
    assert p.audio_track_count == 1


def test_video_clips_can_be_moved_freely_in_time_and_between_video_tracks():
    p = Project()
    a = add_video(p, "a.mp4", 5.0, "A")
    b = add_video(p, "b.mp4", 3.0, "B")
    assert [a.start, b.start] == [pytest.approx(0.0), pytest.approx(5.0)]
    # Перенос на V2 и свободное время.
    assert p.move_clip(b.id, 0.5, track=1)
    assert p.start_of(b.id) == pytest.approx(0.5) and b.track == 1
    assert [i for i, _ in p.video_lanes()] == [0, 1]
    # Возврат на V1 в середину с перекрытием/разрывом — без автоматического выравнивания.
    assert p.move_clip(b.id, 7.0, track=0)
    assert [c.start for c in p.video_lanes()[0][1]] == [pytest.approx(0.0), pytest.approx(7.0)]
    assert p.video_duration == pytest.approx(10.0)
    # Удаление A не сдвигает B; _sync_layout не «схлопывает» осознанно расставленные клипы.
    assert delete_clip(p, a.id)
    assert b.start == pytest.approx(7.0)
    assert p.video_duration == pytest.approx(10.0)
    # Split/trim/duplicate тоже не двигают соседей.
    right_id = split_clip(p, b.id, 8.0)
    right = p.find(right_id)[2]
    assert right.start == pytest.approx(8.0) and right.duration == pytest.approx(2.0)
    trim_clip(p, right.id, in_point=1.5, out_point=3.0)
    assert right.start == pytest.approx(8.5) and right.start + right.duration == pytest.approx(10.0)
    assert b.start == pytest.approx(7.0) and b.duration == pytest.approx(1.0)
    dup_id = duplicate_clip(p, right.id)
    dup = p.find(dup_id)[2]
    assert dup.start == pytest.approx(10.0)


def test_overlay_split_trim_duplicate_and_save_roundtrip(tmp_path):
    p = Project(name="Наложение")
    add_video(p, "base.mp4", 4.0, "База")
    ov = add_video(
        p, "overlay.mp4", 2.0, "Наложение", track=1, start=0.5,
        scale=0.5, x=0.7, y=0.3, mute_source_audio=True,
    )
    right_id = split_clip(p, ov.id, 1.0)  # глобальное время: левая часть 0.5..1.0
    assert right_id
    lane = p.video_lanes()[1][1]
    assert len(lane) == 2 and lane[0].id == ov.id
    left, right = lane
    assert left.start == pytest.approx(0.5) and left.duration == pytest.approx(0.5)
    assert right.start == pytest.approx(1.0) and right.duration == pytest.approx(1.5)
    assert right.track == 1 and right.scale == pytest.approx(0.5) and right.x == pytest.approx(0.7)
    # Обрезка слева у наложения сдвигает старт, сохраняя правый край.
    old_end = right.start + right.duration
    trim_clip(p, right.id, in_point=right.in_point + 0.25)
    assert right.start == pytest.approx(1.25)
    assert right.start + right.duration == pytest.approx(old_end, abs=1e-6)
    # База не сдвинулась.
    assert p.video_lanes()[0][1][0].start == pytest.approx(0.0)
    dup_id = duplicate_clip(p, right.id)
    assert dup_id
    assert len(p.video_lanes()[1][1]) == 3
    assert p.start_of(dup_id) == pytest.approx(right.start + right.duration)
    # Перестановка «Раньше/Позже» для видео меняет старты с соседом по дорожке.
    assert reorder_clip(p, right.id, -1)
    assert right.start == pytest.approx(0.5) and left.start == pytest.approx(1.25)

    out = tmp_path / "multitrack.vcut"
    save_project(p, out)
    loaded = load_project(out)
    assert loaded.video_track_count == 2 and loaded.audio_track_count == 0
    lane2 = loaded.video_lanes()[1][1]
    assert len(lane2) == 3
    saved = next(c for c in loaded.video_clips if c.id == right.id)
    assert saved.track == 1 and saved.start == pytest.approx(0.5)
    assert saved.scale == pytest.approx(0.5) and saved.x == pytest.approx(0.7) and saved.y == pytest.approx(0.3)
    assert saved.mute_source_audio is True


def test_legacy_project_without_layout_loads_sequentially():
    p = Project()
    add_video(p, "a.mp4", 2.0, "A")
    add_video(p, "b.mp4", 1.5, "B")
    add_audio(p, "m.wav", 1.0, kind="music", title="M")
    add_audio(p, "v.wav", 2.0, kind="voice", title="V")
    data = p.to_dict()
    for clip in [*data["video_clips"], *data["audio_clips"]]:
        for key in ("track", "start", "scale", "x", "y"):
            clip.pop(key, None)
    data["version"] = 1
    loaded = Project.from_dict(data)
    assert [c.track for c in loaded.video_clips] == [0, 0]
    assert [c.start for c in loaded.video_clips] == [pytest.approx(0.0), pytest.approx(2.0)]
    assert [c.track for c in loaded.audio_clips] == [0, 0]
    assert [c.start for c in loaded.audio_clips] == [pytest.approx(0.0), pytest.approx(1.0)]
    assert loaded.audio_duration == pytest.approx(3.0)
    assert loaded.video_duration == pytest.approx(3.5)


def test_export_overlay_pip_position_scale_and_timing(assets, tmp_path):
    p = Project(name="PiP экспорт", width=360, height=640, fps=24)
    add_video(p, str(assets["base"]), 1.6, "Красная база")
    add_video(
        p, str(assets["overlay"]), 1.0, "Синий поверх", track=1, start=0.4,
        scale=0.5, x=0.25, y=0.25, mute_source_audio=True,
    )
    out = tmp_path / "overlay.mp4"
    media.export_project(p, out)
    info = media.probe_media(out)
    assert (info.width, info.height) == (360, 640)
    assert info.duration == pytest.approx(1.6, abs=0.12)

    def pixel(at: float, x: int, y: int) -> tuple[int, int, int]:
        img = Image.open(io.BytesIO(media.extract_frame(out, at, 360, 640))).convert("RGB")
        return img.getpixel((x, y))

    # До начала наложения — красная база.
    r0, g0, b0 = pixel(0.15, 90, 160)
    assert r0 > 150 and g0 < 100 and b0 < 100, (r0, g0, b0)
    # Внутри наложения (start=0.4): в верхнем левом квадранте — синий PiP (50% ширины, центр 25%/25%).
    r1, g1, b1 = pixel(0.9, 90, 160)
    assert b1 > 150 and r1 < 100, (r1, g1, b1)
    # Справа/снизу за пределами PiP остаётся красная база.
    r2, g2, b2 = pixel(0.9, 300, 560)
    assert r2 > 150 and b2 < 100, (r2, g2, b2)
    # После окончания наложения (0.4 + 1.0 = 1.4) снова видна база.
    r3, g3, b3 = pixel(1.52, 90, 160)
    assert r3 > 150 and b3 < 100, (r3, g3, b3)


def test_export_v1_can_be_resized_and_moved_too(assets, tmp_path):
    p = Project(name="V1 тоже трансформируется", width=360, height=640, fps=24)
    v1 = add_video(p, str(assets["base"]), 1.6, "Красная основа")
    v1.scale = 0.5
    v1.x = 0.25
    v1.y = 0.25
    out = tmp_path / "v1_scaled.mp4"
    media.export_project(p, out)
    info = media.probe_media(out)
    assert (info.width, info.height) == (360, 640)

    def pixel(at: float, x: int, y: int) -> tuple[int, int, int]:
        img = Image.open(io.BytesIO(media.extract_frame(out, at, 360, 640))).convert("RGB")
        return img.getpixel((x, y))

    # Внутри уменьшенного V1 (50% в верхнем левом квадранте) — красное видео.
    r, g, b = pixel(0.9, 90, 160)
    assert r > 150 and g < 100 and b < 100, (r, g, b)
    # Снаружи — чёрный холст, а не растянутое на весь кадр видео.
    r2, g2, b2 = pixel(0.9, 300, 560)
    assert r2 < 45 and g2 < 45 and b2 < 45, (r2, g2, b2)


def test_export_mixes_audio_tracks_in_parallel(assets, tmp_path):
    p = Project(name="Микс дорожек", width=360, height=640, fps=24)
    add_video(p, str(assets["base"]), 1.6, "База без звука")
    add_audio(p, str(assets["tone1"]), 0.3, kind="music", title="Тон 440", track=0, start=0.2, captions_enabled=False)
    add_audio(p, str(assets["tone2"]), 0.3, kind="voice", title="Тон 880", track=1, start=0.8, captions_enabled=False)
    out = tmp_path / "mixed.mp4"
    media.export_project(p, out)
    info = media.probe_media(out)
    assert info.has_audio and info.duration == pytest.approx(1.6, abs=0.12)
    # Первый тон звучит в 0.2–0.5, второй — в 0.8–1.1; до и после — тишина.
    assert _rms_in_window(out, tmp_path, 0.23, 0.47, "tone1") > 300
    assert _rms_in_window(out, tmp_path, 0.83, 1.07, "tone2") > 300
    assert _rms_in_window(out, tmp_path, 0.0, 0.12, "before") < 30
    assert _rms_in_window(out, tmp_path, 1.25, 1.5, "after") < 30
    # Второй тон не уехал в конец после первого: в окне 0.6–0.75 звука быть не должно.
    assert _rms_in_window(out, tmp_path, 0.58, 0.72, "gap") < 30


def test_overlay_source_audio_enters_mix_at_overlay_start(assets, tmp_path):
    overlay_av = _make_av_video(tmp_path / "overlay_av.mp4", "blue", 880, 1.0)
    long_base = _make_video(tmp_path / "base_long_silent.mp4", "red", 2.2, "360x640")
    p = Project(name="Звук наложения", width=360, height=640, fps=24)
    add_video(p, str(long_base), 2.2, "Тихая красная база")
    add_video(
        p, str(overlay_av), 1.0, "Синее со звуком", track=1, start=0.5,
        scale=0.5, x=0.25, y=0.25, mute_source_audio=False,
    )
    out = tmp_path / "overlay_audio.mp4"
    media.export_project(p, out)
    assert _rms_in_window(out, tmp_path, 0.05, 0.25, "before_overlay") < 30
    assert _rms_in_window(out, tmp_path, 0.72, 1.0, "overlay_tone") > 300
    assert _rms_in_window(out, tmp_path, 1.75, 1.95, "after_overlay") < 30
