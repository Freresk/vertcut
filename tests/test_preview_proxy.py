"""Тесты низколатентного прокси превью, извлечения звука и флага mute исходника."""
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

from vertcut import media, preview_proxy  # noqa: E402
from vertcut.paths import find_tool  # noqa: E402
from vertcut.project import Project, add_video, load_project, save_project, split_clip  # noqa: E402

FFMPEG = str(find_tool("ffmpeg"))


def _make_video(path: Path, color: str, seconds: float = 1.2, with_audio: bool = True) -> Path:
    cmd = [
        FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s=180x320:r=24:d={seconds}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-t", f"{seconds}"]
    cmd += ["-c:a", "aac", "-b:a", "96k", "-shortest"] if with_audio else ["-an"]
    cmd += [str(path)]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-1200:]
    return path


def _rms(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as w:
        raw = w.readframes(w.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    step = max(1, len(samples) // 6000)
    chunk = samples[::step]
    return math.sqrt(sum(x * x for x in chunk) / max(1, len(chunk)))


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("vertcut-proxy-media")
    return {
        "red": _make_video(d / "red.mp4", "red", 1.2, True),
        "blue": _make_video(d / "blue.mp4", "blue", 1.2, True),
        "silent": _make_video(d / "silent.mp4", "green", 0.8, False),
    }


def test_proxy_size_fingerprint_and_caption_independence(clips):
    p = Project(name="Прокси")
    red = add_video(p, str(clips["red"]), 1.2, "Красный")
    add_video(p, str(clips["blue"]), 1.2, "Синий")
    assert preview_proxy.proxy_size(p) == (360, 640)
    fp = preview_proxy.proxy_fingerprint(p)
    assert fp == preview_proxy.proxy_fingerprint(p.clone())
    # Названия, субтитры и их стиль не должны пересобирать прокси.
    p.name = "Другое имя"
    p.subtitles_enabled = True
    p.video_clips[0].title = "Переименовано"
    assert preview_proxy.proxy_fingerprint(p) == fp
    # Границы, порядок и звук исходника — должны.
    p.video_clips[0].in_point = 0.2
    assert preview_proxy.proxy_fingerprint(p) != fp
    p.video_clips[0].in_point = 0.0
    red.mute_source_audio = True
    assert preview_proxy.proxy_fingerprint(p) != fp
    red.mute_source_audio = False
    p.video_clips.reverse()
    assert preview_proxy.proxy_fingerprint(p) != fp


def test_render_proxy_and_fast_frames_change_with_shot(clips, tmp_path):
    p = Project(name="Прокси-рендер")
    add_video(p, str(clips["red"]), 1.2, "Красный")
    add_video(p, str(clips["blue"]), 1.2, "Синий")
    proxy = tmp_path / "proxy.mp4"
    result = preview_proxy.render_preview_proxy(p, proxy)
    assert Path(result) == proxy.resolve() and proxy.exists()
    info = media.probe_media(proxy)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (360, 640)
    assert info.duration == pytest.approx(2.4, abs=0.15)

    import time

    t0 = time.monotonic()
    red_png = preview_proxy.extract_proxy_frame(proxy, 0.25, 360, 640)
    first_seconds = time.monotonic() - t0
    t0 = time.monotonic()
    blue_png = preview_proxy.extract_proxy_frame(proxy, 1.55, 360, 640)
    second_seconds = time.monotonic() - t0
    assert first_seconds < 1.5 and second_seconds < 0.5
    red_img = Image.open(io.BytesIO(red_png)).convert("RGB")
    blue_img = Image.open(io.BytesIO(blue_png)).convert("RGB")
    assert red_img.size == (360, 640) and blue_img.size == (360, 640)
    rr, rg, rb = red_img.getpixel((180, 320))
    br, bg, bb = blue_img.getpixel((180, 320))
    assert rr > 140 and rb < 110, (rr, rg, rb)
    assert bb > 140 and br < 110, (br, bg, bb)


def test_proxy_audio_reflects_source_mute(clips, tmp_path):
    unmuted = Project(name="Со звуком")
    add_video(unmuted, str(clips["red"]), 1.2, "Красный")
    proxy_on = preview_proxy.render_preview_proxy(unmuted, tmp_path / "on.mp4")
    wav_on = media.extract_audio_track(proxy_on, tmp_path / "on.wav")
    assert _rms(wav_on) > 100

    muted = unmuted.clone()
    muted.video_clips[0].mute_source_audio = True
    proxy_off = preview_proxy.render_preview_proxy(muted, tmp_path / "off.mp4")
    wav_off = media.extract_audio_track(proxy_off, tmp_path / "off.wav")
    assert _rms(wav_off) < 15, "При отключённом звуке исходника прокси должен быть тихим"


def test_extract_audio_track_wav_and_no_audio_error(clips, tmp_path):
    out = tmp_path / "part.wav"
    result = media.extract_audio_track(clips["red"], out, start=0.3, end=0.9)
    assert Path(result) == out.resolve() and out.exists()
    with wave.open(str(out), "rb") as w:
        assert w.getnchannels() == 2 and w.getframerate() == 48000 and w.getsampwidth() == 2
        duration = w.getnframes() / w.getframerate()
    assert duration == pytest.approx(0.6, abs=0.08)
    assert _rms(out) > 100

    with pytest.raises(RuntimeError, match="нет звуковой дорожки"):
        media.extract_audio_track(clips["silent"], tmp_path / "none.wav", start=0.0, end=0.5)
    assert not (tmp_path / "none.wav").exists()


def test_generate_silence_wav(tmp_path):
    out = tmp_path / "silence.wav"
    result = media.generate_silence_wav(0.35, out)
    assert Path(result) == out.resolve() and out.exists()
    with wave.open(str(out), "rb") as w:
        assert w.getnchannels() == 2 and w.getframerate() == 48000
        assert w.getnframes() / w.getframerate() == pytest.approx(0.35, abs=0.03)
    assert _rms(out) < 2


def test_mute_flag_persists_in_project_and_split(clips, tmp_path):
    p = Project(name="Сохранить mute")
    red = add_video(p, str(clips["red"]), 1.2, "Красный")
    red.mute_source_audio = True
    path = tmp_path / "muted.vcut"
    save_project(p, path)
    loaded = load_project(path)
    assert loaded.video_clips[0].mute_source_audio is True
    right_id = split_clip(loaded, loaded.video_clips[0].id, 0.6)
    assert right_id
    assert all(c.mute_source_audio is True for c in loaded.video_clips)
