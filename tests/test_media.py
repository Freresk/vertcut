"""Тесты медиа-ядра VertCut: probe, кадры, волна, экспорт.

Тесты интеграционные: генерируют настоящие вертикальные видео/аудио через
ffmpeg во временной папке и проверяют реальный результат ffprobe/декодирования.
Модуль subtitles.py для теста субтитров подменяется крошечной заглушкой,
поэтому тесты не зависят от другого агента и не требуют Whisper.

Запуск (из папки vertcut):
    ..\\.python313\\python.exe -m pytest tests/test_media.py -q
"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

# Встроенный Python проекта (.python313) изолирован и игнорирует PYTHONPATH,
# поэтому добавляем src в sys.path сами — тесты работают без настройки env.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vertcut.media import (  # noqa: E402
    ExportCancelled,
    MediaInfo,
    export_project,
    extract_frame,
    probe_media,
    render_project_frame,
    waveform_peaks,
)
from vertcut.paths import find_tool  # noqa: E402
from vertcut.project import AudioClip, Caption, CaptionWord, Project, VideoClip  # noqa: E402

FFMPEG = str(find_tool("ffmpeg"))
FFPROBE = str(find_tool("ffprobe"))

# Минимальный валидный ASS: крупная белая надпись по центру кадра 1080x1920.
FAKE_ASS = "\n".join(
    [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Montserrat ExtraBold,150,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,0,5,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        r"Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,{\an5\pos(540,960)}ТЕСТ",
        "",
    ]
)


# --------------------------------------------------------------------------
# Вспомогательные функции тестов
# --------------------------------------------------------------------------


def _run(cmd: list, timeout: float = 300.0) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [str(part) for part in cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"Команда завершилась с кодом {result.returncode}: {cmd[:4]}...\n"
        f"{result.stderr.decode('utf-8', 'replace')[-1500:]}"
    )
    return result


def _ffmpeg(*args, timeout: float = 300.0) -> subprocess.CompletedProcess:
    return _run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args],
        timeout=timeout,
    )


def _ffprobe_json(path: Path) -> dict:
    result = _run(
        [FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]
    )
    return json.loads(result.stdout.decode("utf-8", "replace"))


def _png_size(data: bytes) -> tuple[int, int]:
    """Размеры PNG из заголовка IHDR (независимо от кода media.py)."""
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), "ожидался PNG"
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def _decode_png(png: bytes, tmp_path: Path) -> bytes:
    """Распаковать PNG в сырой RGB24 через ffmpeg — для проверок пикселей."""
    frame = tmp_path / "decoded-frame.png"
    frame.write_bytes(png)
    result = _run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", frame,
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    )
    return result.stdout


def _average_rgb(png: bytes, tmp_path: Path) -> tuple[int, int, int]:
    raw = _decode_png(png, tmp_path)
    count = len(raw) // 3
    assert count > 0
    return tuple(round(sum(raw[i::3]) / count) for i in range(3))


def _pixel(raw: bytes, width: int, x: int, y: int) -> tuple[int, int, int]:
    offset = (y * width + x) * 3
    return raw[offset], raw[offset + 1], raw[offset + 2]


def _mean_volume(path: Path, start: float, duration: float) -> float:
    """Средняя громкость отрезка в dB (volumedetect ffmpeg)."""
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-ss", f"{start}", "-t", f"{duration}",
         "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    text = result.stderr.decode("utf-8", "replace")
    match = re.search(r"mean_volume:\s*(-?[0-9.]+) dB", text)
    assert match, f"volumedetect не вернул mean_volume:\n{text[-800:]}"
    return float(match.group(1))


# --------------------------------------------------------------------------
# Генерация исходников (один раз на сессию)
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def assets(tmp_path_factory):
    """Настоящие тестовые медиа: вертикальные видео (со звуком/без/тихим
    звуком), альбомное видео, голосовые wav, шумное видео для отмены."""
    root = tmp_path_factory.mktemp("vertcut-media-assets")

    # Красное вертикальное видео 360x640@30, 2 c, со звуком (синус 440 Гц).
    red = root / "red.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=0xC0392B:s=360x640:r=30:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", red,
    )

    # Синее вертикальное видео без аудиодорожки.
    blue = root / "blue.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=0x1F4E9C:s=360x640:r=30:d=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an",
        "-movflags", "+faststart", blue,
    )

    # Зелёное вертикальное видео с ТИХОЙ аудиодорожкой.
    quiet = root / "quiet.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=0x2E7D32:s=360x640:r=30:d=2",
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-t", "2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-shortest", quiet,
    )

    # Альбомное видео 640x360: левая половина красная, правая синяя.
    landscape = root / "landscape.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=0xE0E0E0:s=640x360:r=30:d=2",
        "-vf",
        "drawbox=x=0:y=0:w=320:h=360:color=red:t=fill,"
        "drawbox=x=320:y=0:w=320:h=360:color=blue:t=fill",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", landscape,
    )

    # Голосовые wav: 2.5 c (660 Гц) и 1 c (880 Гц), стерео 48 кГц.
    voice = root / "voice.wav"
    _ffmpeg(
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=2.5",
        "-ac", "2", "-c:a", "pcm_s16le", voice,
    )
    voice_short = root / "voice-short.wav"
    _ffmpeg(
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1",
        "-ac", "2", "-c:a", "pcm_s16le", voice_short,
    )
    silence = root / "silence.wav"
    _ffmpeg(
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-t", "1", "-c:a", "pcm_s16le", silence,
    )

    # Шумное видео 8 c для проверки отмены (кодируется заметно дольше 0.5 c).
    noise = root / "noise.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=360x640:r=30:d=8",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p", "-an",
        noise,
    )

    return types.SimpleNamespace(
        root=root, red=red, blue=blue, quiet=quiet, landscape=landscape,
        voice=voice, voice_short=voice_short, silence=silence, noise=noise,
    )


# --------------------------------------------------------------------------
# Импорт и probe
# --------------------------------------------------------------------------


def test_importing_media_does_not_import_subtitles():
    """subtitles импортируется лениво — только при экспорте с субтитрами."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(SRC_DIR)!r}); "
        "import vertcut.media; "
        "print('vertcut.subtitles' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert result.stdout.decode().strip() == "False"


def test_probe_media_video_audio_and_audio_only(assets):
    info = probe_media(assets.red)
    assert isinstance(info, MediaInfo)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (360, 640)
    assert info.fps == pytest.approx(30.0, abs=0.1)
    assert info.duration == pytest.approx(2.0, abs=0.15)

    silent_video = probe_media(assets.blue)
    assert silent_video.has_video and not silent_video.has_audio
    assert (silent_video.width, silent_video.height) == (360, 640)
    assert silent_video.duration == pytest.approx(2.0, abs=0.15)

    landscape = probe_media(assets.landscape)
    assert (landscape.width, landscape.height) == (640, 360)
    assert landscape.has_video and not landscape.has_audio
    assert landscape.fps == pytest.approx(30.0, abs=0.1)

    audio = probe_media(assets.voice)
    assert audio.has_audio and not audio.has_video
    assert (audio.width, audio.height) == (0, 0)
    assert audio.fps == 0.0
    assert audio.duration == pytest.approx(2.5, abs=0.1)

    # Path и str одинаково принимаются.
    assert probe_media(str(assets.voice)) == audio


def test_probe_media_missing_and_broken_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe_media(tmp_path / "missing.mp4")
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is definitely not a video")
    with pytest.raises(RuntimeError):
        probe_media(broken)


# --------------------------------------------------------------------------
# Кадры
# --------------------------------------------------------------------------


def test_extract_frame_dimensions_center_crop_and_end_frame(assets, tmp_path):
    png = extract_frame(assets.red, 0.5, 180, 320)
    assert _png_size(png) == (180, 320)
    red, green, blue = _average_rgb(png, tmp_path)
    assert red > 140 and red - blue > 80 and green < 120

    # Альбомный исходник 640x360 -> вертикальный кадр 180x320: crop по центру.
    png = extract_frame(assets.landscape, 0.5, 180, 320)
    assert _png_size(png) == (180, 320)
    raw = _decode_png(png, tmp_path)
    left = _pixel(raw, 180, 5, 160)
    right = _pixel(raw, 180, 175, 160)
    assert left[0] > 180 and left[2] < 80, f"слева должен быть красный: {left}"
    assert right[2] > 180 and right[0] < 80, f"справа должен быть синий: {right}"
    # Верх/низ тоже заполнены картинкой, а не чёрными полями (нет letterbox).
    top = _pixel(raw, 180, 5, 3)
    assert max(top) > 80, f"сверху чёрное поле: {top}"

    # Время за концом файла -> последний кадр (синий), а не ошибка/чёрный.
    beyond = extract_frame(assets.blue, 30.0, 90, 160)
    assert _png_size(beyond) == (90, 160)
    r, g, b = _average_rgb(beyond, tmp_path)
    assert b > 120 and b > r + 60, f"ожидался последний синий кадр: {(r, g, b)}"

    # Отрицательное время -> первый кадр.
    start = extract_frame(assets.blue, -5.0, 45, 80)
    assert _png_size(start) == (45, 80)
    assert _average_rgb(start, tmp_path)[2] > 120

    with pytest.raises(FileNotFoundError):
        extract_frame(tmp_path / "missing.mp4", 0.0)


def test_render_project_frame_timeline(assets, tmp_path):
    project = Project()
    project.video_clips = [
        VideoClip(path=str(assets.red), title="red", source_duration=2.0, in_point=0.0, out_point=1.0),
        VideoClip(path=str(assets.blue), title="blue", source_duration=2.0, in_point=0.0, out_point=1.0),
    ]
    assert project.video_duration == pytest.approx(2.0)

    first = render_project_frame(project, 0.25, 90, 160)
    assert _png_size(first) == (90, 160)
    r, g, b = _average_rgb(first, tmp_path)
    assert r > 140 and r > b + 80, f"первый клип должен быть красным: {(r, g, b)}"

    second = render_project_frame(project, 1.25, 90, 160)
    r, g, b = _average_rgb(second, tmp_path)
    assert b > 110 and b > r + 50, f"второй клип должен быть синим: {(r, g, b)}"

    # Вне видео: и после конца, и до начала — чёрный PNG нужного размера.
    for moment in (2.5, 3.0, -0.5):
        black = render_project_frame(project, moment, 90, 160)
        assert _png_size(black) == (90, 160)
        assert max(_average_rgb(black, tmp_path)) <= 12, f"t={moment}: ожидался чёрный кадр"

    # Пустой проект и отсутствующий исходник не роняют предпросмотр.
    empty = Project()
    black = render_project_frame(empty, 0.0, 64, 64)
    assert _png_size(black) == (64, 64) and max(_average_rgb(black, tmp_path)) <= 12

    missing = Project()
    missing.video_clips = [
        VideoClip(path=str(tmp_path / "nope.mp4"), title="nope", source_duration=1.0)
    ]
    black = render_project_frame(missing, 0.1, 64, 64)
    assert _png_size(black) == (64, 64) and max(_average_rgb(black, tmp_path)) <= 12


# --------------------------------------------------------------------------
# Волна
# --------------------------------------------------------------------------


def test_waveform_peaks(assets, tmp_path):
    peaks = waveform_peaks(assets.voice, samples=120)
    assert len(peaks) == 120
    assert all(isinstance(p, float) and 0.0 <= p <= 1.0 for p in peaks)
    assert max(peaks) == pytest.approx(1.0, abs=1e-6)
    assert sum(peaks) / len(peaks) > 0.5  # постоянный громкий синус

    # Видео без аудиодорожки и тихий wav -> нули, без исключений.
    assert waveform_peaks(assets.blue, samples=32) == [0.0] * 32
    silent = waveform_peaks(assets.silence, samples=16)
    assert len(silent) == 16 and max(silent) == 0.0

    # Видео со звуком тоже даёт волну.
    peaks_from_video = waveform_peaks(assets.red, samples=40)
    assert len(peaks_from_video) == 40 and max(peaks_from_video) > 0.9
    # samples=1 -> один пик.
    assert waveform_peaks(assets.voice, samples=1) == pytest.approx([1.0])

    with pytest.raises(FileNotFoundError):
        waveform_peaks(tmp_path / "missing.wav")


# --------------------------------------------------------------------------
# Экспорт
# --------------------------------------------------------------------------


def test_export_two_clips_concat_with_source_audio(assets, tmp_path):
    project = Project()
    project.video_clips = [
        # У красного клипа есть звук, у синего — нет: проверяем оба пути и склейку.
        # in_point задан не с нуля — экспорт должен вырезать именно этот отрезок.
        VideoClip(path=str(assets.red), title="red", source_duration=2.0, in_point=0.5, out_point=1.5),
        VideoClip(path=str(assets.blue), title="blue", source_duration=2.0, in_point=1.0, out_point=2.0),
    ]
    out_file = tmp_path / "nested" / "two.mp4"  # родительской папки ещё нет — создаётся
    seen: list[float] = []
    result = export_project(project, out_file, progress=seen.append)

    assert isinstance(result, Path)
    assert result == out_file.resolve()
    assert result.exists() and result.stat().st_size > 20_000
    assert seen[0] == 0.0
    assert seen[-1] == pytest.approx(1.0)
    assert all(0.0 <= fraction <= 1.0 for fraction in seen)
    assert seen == sorted(seen), f"прогресс должен только расти: {seen}"
    assert [p.name for p in out_file.parent.iterdir() if ".part-" in p.name] == []

    info = probe_media(result)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (1080, 1920)
    assert info.fps == pytest.approx(30.0, abs=0.05)
    assert info.duration == pytest.approx(2.0, abs=0.2)

    details = _ffprobe_json(result)
    streams = details["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next(s for s in streams if s["codec_type"] == "audio")
    assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
    assert (video["width"], video["height"]) == (1080, 1920)
    assert video["r_frame_rate"] == "30/1"
    assert int(video["nb_frames"]) == 60
    assert audio["codec_name"] == "aac"
    assert audio["sample_rate"] == "48000" and int(audio["channels"]) == 2

    # +faststart: индекс moov в начале файла, до mdat.
    payload = result.read_bytes()
    assert payload.find(b"moov") != -1 and payload.find(b"moov") < payload.find(b"mdat")

    # Первая секунда — звук исходного красного клипа, вторая — тишина
    # (у синего клипа аудиодорожки нет, ей на смену пришла тишина).
    assert _mean_volume(result, 0.2, 0.5) > -50
    assert _mean_volume(result, 1.2, 0.5) < -70

    # Картинка: 0.5 c — красный клип, 1.5 c — синий.
    r, g, b = _average_rgb(extract_frame(result, 0.5, 90, 160), tmp_path)
    assert r > 130 and r > b + 70, f"0.5 c должен быть красным: {(r, g, b)}"
    r, g, b = _average_rgb(extract_frame(result, 1.5, 90, 160), tmp_path)
    assert b > 100 and b > r + 40, f"1.5 c должен быть синим: {(r, g, b)}"

    # Повторный экспорт перезаписывает файл (а не падает из-за -y/существования).
    again = export_project(project, out_file)
    assert again == result and again.exists()


def test_export_mixes_audio_clips_over_video_and_pads_to_longer_audio(assets, tmp_path):
    project = Project()
    # У зелёного видео тихий звук; голос длиннее видео (2.5 c против 1 c).
    project.video_clips = [
        VideoClip(path=str(assets.quiet), title="quiet", source_duration=2.0, in_point=0.0, out_point=1.0)
    ]
    project.audio_clips = [
        AudioClip(path=str(assets.voice), title="voice", source_duration=2.5, in_point=0.0, out_point=2.5,
                  kind="voice"),
    ]
    out_file = tmp_path / "long.mp4"
    result = export_project(project, out_file)

    info = probe_media(result)
    assert info.duration == pytest.approx(2.5, abs=0.2)
    assert (info.width, info.height) == (1080, 1920)

    details = _ffprobe_json(result)
    video = next(s for s in details["streams"] if s["codec_type"] == "video")
    # Видео продлено до длительности аудио (tpad клонирует последний кадр).
    assert float(video["duration"]) == pytest.approx(2.5, abs=0.2)
    assert int(video["nb_frames"]) >= 72  # ~75 кадров = 2.5 c * 30 fps

    # Голос слышен и после конца исходного видео.
    assert _mean_volume(result, 0.2, 0.5) > -50
    assert _mean_volume(result, 1.6, 0.6) > -50

    # В хвосте — продлённый последний кадр (зелёный фон), а не чёрный.
    r, g, b = _average_rgb(extract_frame(result, 2.2, 72, 128), tmp_path)
    assert g > r + 25 and g > b + 25, f"ожидался зелёный продлённый кадр: {(r, g, b)}"


def test_export_audio_only_project_concatenates_audio_clips(assets, tmp_path):
    """Без видео: чёрный холст 1080x1920 и последовательные аудиоклипы с нуля."""
    project = Project()
    project.audio_clips = [
        AudioClip(path=str(assets.voice), title="voice-1", source_duration=2.5, in_point=0.0, out_point=1.0,
                  kind="voice"),
        AudioClip(path=str(assets.voice_short), title="music-1", source_duration=1.0, in_point=0.0,
                  out_point=1.0, kind="music"),
    ]
    pairs: list[tuple[float, float]] = []
    result = export_project(
        project, tmp_path / "audio-only.mp4",
        progress=lambda done, total: pairs.append((done, total)),
    )
    assert result.exists() and result.stat().st_size > 10_000

    # Дополнительно поддерживается прогресс вида (сделано_секунд, всего_секунд).
    assert pairs, "двухаргументный progress должен вызываться"
    assert all(done <= total for done, total in pairs)
    assert all(total == pytest.approx(2.0, abs=0.2) for _done, total in pairs)
    assert pairs[0][0] == pytest.approx(0.0, abs=1e-6)
    assert pairs[-1][0] == pytest.approx(pairs[-1][1], abs=1e-6)
    assert [done for done, _total in pairs] == sorted(done for done, _total in pairs)

    info = probe_media(result)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (1080, 1920)
    assert info.fps == pytest.approx(30.0, abs=0.05)
    assert info.duration == pytest.approx(2.0, abs=0.2)

    # Оба клипа слышны на своих местах.
    assert _mean_volume(result, 0.2, 0.5) > -50
    assert _mean_volume(result, 1.2, 0.5) > -50

    # Видеодорожка — чёрный холст.
    png = extract_frame(result, 0.5, 54, 96)
    assert _png_size(png) == (54, 96)
    assert max(_average_rgb(png, tmp_path)) <= 12


def test_export_burns_subtitles_via_lazy_build_ass_text(monkeypatch, assets, tmp_path):
    calls: list = []

    def build_ass_text(project):
        calls.append(project)
        return FAKE_ASS

    fake = types.ModuleType("vertcut.subtitles")
    fake.build_ass_text = build_ass_text
    # Подменяем модуль субтитров на время теста (настоящий писать не обязателен).
    monkeypatch.setitem(sys.modules, "vertcut.subtitles", fake)

    project = Project()
    project.video_clips = [
        VideoClip(path=str(assets.blue), title="blue", source_duration=2.0, in_point=0.0, out_point=2.0)
    ]
    project.audio_clips = [
        AudioClip(
            path=str(assets.voice), title="voice", source_duration=2.5, in_point=0.0, out_point=2.0,
            kind="voice",
            captions=[
                Caption(start=0.0, end=2.0, text="ТЕСТ", words=[CaptionWord(start=0.0, end=2.0, text="ТЕСТ")])
            ],
        )
    ]
    assert project.timeline_captions(), "в проекте должны быть активные субтитры"

    out_with = export_project(project, tmp_path / "with-subs.mp4")
    assert calls == [project], "build_ass_text должен вызваться ровно один раз с проектом"
    assert out_with.exists()
    assert probe_media(out_with).duration == pytest.approx(2.0, abs=0.2)

    # Белая надпись вжигается в синий кадр: появляются светлые пиксели.
    raw_with = _decode_png(extract_frame(out_with, 0.5, 540, 960), tmp_path)
    bright_with = sum(1 for i in range(0, len(raw_with), 3) if raw_with[i] > 190 and raw_with[i + 1] > 190)
    assert bright_with > 300, f"субтитры не вжигаются: светлых пикселей {bright_with}"

    # При выключенных субтитрах build_ass_text вообще не вызывается.
    project.subtitles_enabled = False

    def must_not_be_called(_project):
        raise AssertionError("build_ass_text не должен вызываться при выключенных субтитрах")

    fake.build_ass_text = must_not_be_called
    out_without = export_project(project, tmp_path / "without-subs.mp4")
    assert out_without.exists()
    raw_without = _decode_png(extract_frame(out_without, 0.5, 540, 960), tmp_path)
    bright_without = sum(1 for i in range(0, len(raw_without), 3) if raw_without[i] > 190 and raw_without[i + 1] > 190)
    assert bright_without < 30, f"без субтитров кадр должен быть чистым синим: {bright_without}"
    assert calls == [project], "build_ass_text не должен вызываться при выключенных субтитрах"


def test_export_cancel_removes_partial_output(assets, tmp_path):
    project = Project()
    project.video_clips = [
        VideoClip(path=str(assets.noise), title="noise", source_duration=8.0, in_point=0.0, out_point=8.0)
    ]
    out_file = tmp_path / "cancel.mp4"
    event = threading.Event()
    safety = threading.Timer(30.0, event.set)  # страховка, чтобы тест не висел
    safety.start()
    seen: list[float] = []

    def on_progress(fraction: float) -> None:
        seen.append(fraction)
        if fraction > 0.0:
            event.set()  # отменяем уже посреди кодирования

    started = time.monotonic()
    try:
        with pytest.raises(ExportCancelled) as excinfo:
            export_project(project, out_file, progress=on_progress, cancel_event=event)
    finally:
        safety.cancel()
    elapsed = time.monotonic() - started

    assert str(excinfo.value)
    assert elapsed < 25.0, f"отмена должна срабатывать быстро, заняла {elapsed:.1f} c"
    assert any(fraction > 0.0 for fraction in seen), "отмена должна произойти уже в процессе кодирования"
    assert not out_file.exists(), "недописанный файл не должен оставаться"
    assert [p.name for p in tmp_path.iterdir() if ".part-" in p.name] == []

    # Уже установленный event — немедленная отмена, ffmpeg не запускается.
    preset = threading.Event()
    preset.set()
    with pytest.raises(ExportCancelled):
        export_project(project, out_file, cancel_event=preset)
    assert not out_file.exists()
    assert issubclass(ExportCancelled, RuntimeError)


def test_export_errors_are_runtime_error(assets, tmp_path):
    # Нет исходника.
    missing = Project()
    missing.video_clips = [
        VideoClip(path=str(tmp_path / "missing.mp4"), title="missing", source_duration=1.0)
    ]
    out_missing = tmp_path / "missing-out.mp4"
    with pytest.raises(RuntimeError, match="Не найден"):
        export_project(missing, out_missing)
    assert not out_missing.exists()

    # Битый файл (ffprobe не может его прочитать).
    broken_file = tmp_path / "broken.mp4"
    broken_file.write_bytes(b"this is definitely not a video")
    broken = Project()
    broken.video_clips = [VideoClip(path=str(broken_file), title="broken", source_duration=1.0)]
    out_broken = tmp_path / "broken-out.mp4"
    with pytest.raises(RuntimeError, match="broken.mp4"):
        export_project(broken, out_broken)
    assert not out_broken.exists()

    # Пустой проект.
    with pytest.raises(RuntimeError, match="пуст"):
        export_project(Project(), tmp_path / "empty.mp4")

    # ffmpeg падает уже после успешного ffprobe: in_point за реальным концом файла
    # (source_duration в модели «врёт», что файл длиннее). Важно: RuntimeError
    # с хвостом stderr, а не голый CalledProcessError/пустой файл.
    beyond = Project()
    beyond.video_clips = [
        VideoClip(path=str(assets.blue), title="beyond", source_duration=5.0, in_point=4.5, out_point=5.0)
    ]
    out_beyond = tmp_path / "beyond.mp4"
    with pytest.raises(RuntimeError) as excinfo:
        export_project(beyond, out_beyond)
    message = str(excinfo.value)
    assert "Ошибка экспорта" in message and "ffmpeg" in message
    assert "beyond" in message and "blue.mp4" in message and "за пределами файла" in message
    assert not out_beyond.exists()
    assert [p.name for p in tmp_path.iterdir() if ".part-" in p.name] == []
