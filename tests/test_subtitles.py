"""Тесты субтитров VertCut: разбивка слов, ASS, шрифт/libass, распознавание речи."""
from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from vertcut import paths, subtitles
from vertcut.project import AudioClip, Caption, CaptionWord, Project, SubtitleStyle, add_audio

# Образец пользователя — только для ручной/интеграционной сверки, в репозиторий
# не копируется. Если файла нет, тест с ним пропускается.
SAMPLE_VIDEO = Path(
    r"C:\Users\PC\OneDrive\Desktop\Shorts\Готовые"
    r"\КОРОЧЕ_ГОВОРЯ_ВСЕ_В_МИРЕ_СТАЛО_ПЛАТНЫМ_[get-save_2026-12-26_00-11-08\01.mp4"
)


# ----------------------------- вспомогательные -----------------------------


def _words(*items: tuple[float, float, str]) -> list[CaptionWord]:
    return [CaptionWord(start=start, end=end, text=text) for start, end, text in items]


def _standard_caption() -> Caption:
    """«В мире стало платным.» — фраза как в образце (4 слова, 21 символ)."""
    return Caption(
        start=1.0,
        end=2.3,
        text="В мире стало платным.",
        words=_words(
            (1.0, 1.2, "В"),
            (1.2, 1.45, "мире"),
            (1.45, 1.75, "стало"),
            (1.75, 2.3, "платным."),
        ),
    )


def _caption_project(
    caption: Caption | None = None,
    *,
    style: SubtitleStyle | None = None,
    clip_kwargs: dict | None = None,
    project_kwargs: dict | None = None,
) -> Project:
    project = Project(subtitle_style=style if style is not None else SubtitleStyle(), **(project_kwargs or {}))
    if caption is not None:
        kwargs = {"path": "voice.wav", "title": "Озвучка", "source_duration": 20.0, "captions": [caption]}
        kwargs.update(clip_kwargs or {})
        project.audio_clips.append(AudioClip(**kwargs))
    return project


def _time_to_cs(value: str) -> int:
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})\.(\d{2})", value)
    assert match, f"не ASS-таймкод: {value!r}"
    hours, minutes, seconds, centiseconds = (int(part) for part in match.groups())
    return ((hours * 60 + minutes) * 60 + seconds) * 100 + centiseconds


def _dialogues(ass_text: str) -> list[dict]:
    """Разобрать строки Dialogue на поля (Text — последнее поле, с запятыми)."""
    rows: list[dict] = []
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        fields = line[len("Dialogue:"):].strip().split(",", 9)
        assert len(fields) == 10, f"ожидалось 10 полей Dialogue: {line!r}"
        rows.append(
            {
                "layer": fields[0],
                "start": fields[1],
                "end": fields[2],
                "start_cs": _time_to_cs(fields[1]),
                "end_cs": _time_to_cs(fields[2]),
                "style": fields[3],
                "text": fields[9],
            }
        )
    return rows


def _visible(text: str) -> str:
    """Видимый текст события: без override-блоков, с раскрытыми \\N, \\{, \\}, \\\\."""
    without_tags = re.sub(r"\{\\[^{}]*\}", "", text)
    parts: list[str] = []
    index = 0
    while index < len(without_tags):
        char = without_tags[index]
        if char == "\\" and index + 1 < len(without_tags):
            nxt = without_tags[index + 1]
            if nxt in ("N", "n"):
                parts.append("\n")
            elif nxt == "h":
                parts.append(" ")
            elif nxt in "\\{}":
                parts.append(nxt)
            else:
                parts.append(nxt)
            index += 2
        else:
            parts.append(char)
            index += 1
    return "".join(parts)


def _highlighted(text: str, highlight_bgr: str = "4DE3FF", text_bgr: str = "FFFFFF") -> list[str]:
    """Токены, обёрнутые цветом активного слова и сброшенные обратно в белый."""
    pattern = r"\{\\c&H" + highlight_bgr + r"&\}(.*?)\{\\c&H" + text_bgr + r"&\}"
    return re.findall(pattern, text)


def _words_dicts(*items: tuple[float, float, str]) -> list[dict]:
    return [{"word": f" {text}", "start": start, "end": end} for start, end, text in items]


def _write_sine_wav(path: Path, seconds: float = 2.0, rate: int = 16000) -> None:
    import array

    samples = array.array("h", (int(12000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(int(seconds * rate))))
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(samples.tobytes())


def _require_ffmpeg() -> Path:
    try:
        return paths.find_tool("ffmpeg")
    except Exception as exc:  # pragma: no cover - зависит от окружения
        pytest.skip(f"ffmpeg недоступен: {exc}")


def _require_whisper_runtime() -> None:
    try:
        import faster_whisper  # noqa: F401
    except Exception as exc:  # pragma: no cover - зависит от окружения
        pytest.skip(f"faster-whisper не установлен: {exc}")
    try:
        paths.find_whisper_model()
    except Exception as exc:  # pragma: no cover - зависит от окружения
        pytest.skip(f"нет локальной модели распознавания: {exc}")


# ============================ make_captions ============================


def test_make_captions_groups_by_max_words():
    raw = _words_dicts(
        (0.0, 0.3, "слово0"),
        (0.4, 0.7, "слово1"),
        (0.8, 1.1, "слово2"),
        (1.2, 1.5, "слово3"),
        (1.6, 1.9, "слово4"),
    )
    captions = subtitles.make_captions(raw, max_words=2, max_chars=100)
    assert [len(c.words) for c in captions] == [2, 2, 1]
    assert [c.text for c in captions] == ["слово0 слово1", "слово2 слово3", "слово4"]
    assert captions[0].start == pytest.approx(0.0)
    assert captions[0].end == pytest.approx(0.7)
    assert captions[1].start == pytest.approx(0.8)
    assert captions[2].end == pytest.approx(1.9)
    assert all(isinstance(c, Caption) for c in captions)
    assert all(isinstance(w, CaptionWord) for c in captions for w in c.words)


def test_make_captions_groups_by_max_chars():
    raw = _words(*[(0.0, 0.3, "один"), (0.3, 0.6, "два"), (0.6, 0.9, "три"), (0.9, 1.2, "четыре")])
    captions = subtitles.make_captions(raw, max_words=10, max_chars=10, max_duration=10.0)
    # «один два» = 8 символов, «один два три» = 12 > 10; «три четыре» = 10 — ровно лимит.
    assert [c.text for c in captions] == ["один два", "три четыре"]
    assert [len(c.words) for c in captions] == [2, 2]


def test_make_captions_groups_by_max_duration():
    raw = _words((0.0, 0.5, "раз"), (0.5, 1.1, "два"), (1.1, 1.9, "три"))
    captions = subtitles.make_captions(raw, max_words=10, max_chars=100, max_duration=1.2)
    # 0.0–1.1 = 1.1 с помещается; с «три» было бы 1.9 > 1.2.
    assert [c.text for c in captions] == ["раз два", "три"]
    assert captions[0].end == pytest.approx(1.1)
    assert captions[1].start == pytest.approx(1.1)
    assert captions[1].end == pytest.approx(1.9)


def test_make_captions_breaks_on_pause():
    raw = _words(
        (0.0, 0.3, "Привет,"),
        (0.3, 0.6, "мир"),
        (1.2, 1.5, "Как"),
        (1.5, 1.8, "дела?"),
    )
    captions = subtitles.make_captions(raw, max_words=4, max_chars=100, max_duration=10.0)
    assert [c.text for c in captions] == ["Привет, мир", "Как дела?"]
    # пауза 0.6 с (> 0.35) разрезает, хотя лимиты не достигнуты
    assert captions[0].end == pytest.approx(0.6)
    assert captions[1].start == pytest.approx(1.2)


def test_make_captions_breaks_after_sentence_punctuation():
    raw = _words(
        (0.0, 0.2, "Привет,"),
        (0.2, 0.4, "мир!"),
        (0.4, 0.6, "Как"),
        (0.6, 0.8, "дела?"),
        (0.8, 1.0, "Хорошо"),
    )
    captions = subtitles.make_captions(raw, max_words=6, max_chars=100, max_duration=10.0)
    # Запятая — не конец фразы; «!» и «?» — конец.
    assert [c.text for c in captions] == ["Привет, мир!", "Как дела?", "Хорошо"]


def test_make_captions_punctuation_with_quotes_closes_sentence():
    raw = _words((0.0, 0.2, "Он"), (0.2, 0.4, "сказал:"), (0.4, 0.6, "«Да!»"), (0.6, 0.8, "Потом"))
    captions = subtitles.make_captions(raw, max_words=6, max_chars=100, max_duration=10.0)
    assert [c.text for c in captions] == ["Он сказал:", "«Да!»", "Потом"]


def test_make_captions_empty_or_garbage_input():
    assert subtitles.make_captions([]) == []
    assert subtitles.make_captions(None) == []
    assert subtitles.make_captions([{"word": "   ", "start": 0.0, "end": 1.0}]) == []
    assert subtitles.make_captions([{"word": "нет времени", "start": "abc", "end": None}]) == []


def test_make_captions_accepts_whisper_dicts_objects_and_tuples():
    raw = [
        CaptionWord(0.0, 0.2, "Раз"),
        {"word": " два", "start": 0.2, "end": 0.4},
        {"text": "  три\n", "start": 0.4, "end": 0.6},
        SimpleNamespace(word=" четыре", start=0.6, end=0.8),
        (0.8, 1.0, "пять"),
    ]
    captions = subtitles.make_captions(raw, max_words=10, max_chars=100)
    assert len(captions) == 1
    assert captions[0].text == "Раз два три четыре пять"
    assert [w.text for w in captions[0].words] == ["Раз", "два", "три", "четыре", "пять"]
    assert [w.start for w in captions[0].words] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])


def test_make_captions_repairs_zero_length_words():
    raw = _words((0.0, 0.2, "Раз"), (0.2, 0.2, "и"), (0.2, 0.5, "два."))
    captions = subtitles.make_captions(raw)
    assert len(captions) == 1
    words = captions[0].words
    assert all(w.end > w.start for w in words)
    assert words[1].start == pytest.approx(0.2)
    assert words[1].end == pytest.approx(0.2 + subtitles.MIN_WORD_DURATION)
    assert captions[0].end == pytest.approx(0.5)


def test_make_captions_keeps_single_long_word_as_caption():
    raw = _words((0.0, 0.4, "сверхдлинноеслово"), (0.4, 0.8, "да."))
    captions = subtitles.make_captions(raw, max_words=4, max_chars=8)
    assert [c.text for c in captions] == ["сверхдлинноеслово", "да."]


def test_make_captions_attaches_punctuation_only_tokens():
    raw = _words(
        (0.0, 0.1, "—"),
        (0.1, 0.3, "Это"),
        (0.3, 0.4, "—"),
        (0.4, 0.7, "тест."),
        (0.7, 0.9, "Да"),
    )
    captions = subtitles.make_captions(raw, max_words=6, max_chars=100)
    assert captions[0].text == "— Это — тест."
    assert [w.text for w in captions[0].words] == ["— Это —", "тест."]
    assert captions[0].words[0].start == pytest.approx(0.0)
    assert captions[0].words[0].end == pytest.approx(0.4)
    assert captions[1].text == "Да"


def test_make_captions_sorts_unordered_words():
    raw = _words((0.5, 0.8, "второе."), (0.0, 0.3, "Первое"))
    captions = subtitles.make_captions(raw)
    assert [c.text for c in captions] == ["Первое второе."]
    assert captions[0].start == pytest.approx(0.0)
    assert captions[0].end == pytest.approx(0.8)
    assert [w.text for w in captions[0].words] == ["Первое", "второе."]


# ============================ перенос строк ============================


def test_font_path_points_to_montserrat_extrabold():
    path = subtitles.font_path()
    assert isinstance(path, Path)
    assert path.is_file()
    assert path.name == "Montserrat-ExtraBold.ttf"
    assert path.parent == paths.FONTS_DIR
    assert path.read_bytes()[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"true")


def test_wrap_caption_lines_matches_reference_breaks():
    style = SubtitleStyle(font_size=86.0, max_words=4)
    # В образце: «В МИРЕ СТАЛО» / «ПЛАТНЫМ.» — вся фраза не влезает в 1060 px.
    assert subtitles.wrap_caption_lines("в мире стало платным.", style) == ["В МИРЕ СТАЛО", "ПЛАТНЫМ."]
    assert subtitles.wrap_caption_lines("Подошла моя очередь", style) == ["ПОДОШЛА МОЯ", "ОЧЕРЕДЬ"]
    # «ГДЕ Я С ДИНОЗАВРОМ» = 1080 px — шире лимита 1060, поэтому «С» остаётся
    # на первой строке, а «ДИНОЗАВРОМ ИГРАЛ» (1047 px) помещается во вторую.
    assert subtitles.wrap_caption_lines("Где я с динозавром играл", style) == ["ГДЕ Я С", "ДИНОЗАВРОМ ИГРАЛ"]


def test_wrap_caption_lines_respects_uppercase_switch():
    style = SubtitleStyle(font_size=86.0)
    assert subtitles.wrap_caption_lines("Привет, мир!", style) == ["ПРИВЕТ, МИР!"]
    lower_style = SubtitleStyle(font_size=86.0, uppercase=False)
    assert subtitles.wrap_caption_lines("Привет, мир!", lower_style) == ["Привет, мир!"]


def test_wrap_caption_lines_respects_max_words_per_line():
    style = SubtitleStyle(font_size=40.0, max_words=2)
    # При 40 px фраза целиком уже помещается по ширине, но лимит 2 слова режет строку.
    assert subtitles.wrap_caption_lines("один два три четыре пять", style) == ["ОДИН ДВА", "ТРИ ЧЕТЫРЕ", "ПЯТЬ"]
    assert subtitles.wrap_caption_tokens("один два три четыре пять".split(), style) == [[0, 1], [2, 3], [4]]


def test_wrap_caption_lines_empty_and_whitespace():
    style = SubtitleStyle()
    assert subtitles.wrap_caption_lines("", style) == []
    assert subtitles.wrap_caption_lines("   \n\t  ", style) == []
    assert subtitles.wrap_caption_tokens([], style) == []
    assert subtitles.wrap_caption_tokens(["", "  "], style) == []


def test_wrap_caption_lines_long_text_keeps_words_and_fits():
    style = SubtitleStyle(font_size=86.0, max_words=8)
    source = "один два три четыре пять шесть семь восемь девять десять оченьдлинноеслово"
    lines = subtitles.wrap_caption_lines(source, style)
    assert len(lines) >= 2
    assert all(line.strip() for line in lines)
    flat = " ".join(lines)
    assert flat == source.upper()
    assert sorted(flat.split()) == sorted(source.upper().split())
    # идемпотентность: каждая полученная строка сама по себе уже не переносится
    for line in lines:
        assert subtitles.wrap_caption_lines(line, style) == [line]


def test_wrap_caption_tokens_returns_original_indices_and_handles_empty_tokens():
    style = SubtitleStyle(font_size=86.0, max_words=4)
    tokens = ["в", "", "мире", "стало", " ", "платным."]
    groups = subtitles.wrap_caption_tokens(tokens, style)
    assert groups == [[0, 2, 3], [5]]
    assert [" ".join(tokens[i].upper() for i in group) for group in groups] == ["В МИРЕ СТАЛО", "ПЛАТНЫМ."]


def test_wrap_uses_font_size_so_bigger_text_wraps_earlier():
    small = subtitles.wrap_caption_lines("один два три четыре", SubtitleStyle(font_size=50.0, max_words=8))
    big = subtitles.wrap_caption_lines("один два три четыре", SubtitleStyle(font_size=150.0, max_words=8))
    assert len(small) == 1
    assert len(big) > 1


# ============================ build_ass_text ============================


def test_empty_project_gives_valid_empty_ass():
    ass = subtitles.build_ass_text(Project())
    assert ass.startswith("[Script Info]")
    for expected in (
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "ScaledBorderAndShadow: yes",
        "[V4+ Styles]",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ):
        assert expected in ass
    assert "Dialogue:" not in ass
    assert ass.endswith("\n")
    styles_section = ass.split("[V4+ Styles]")[1].split("[Events]")[0].strip().splitlines()
    events_section = ass.split("[Events]")[1].strip().splitlines()
    style_format = styles_section[0][len("Format:"):].split(",")
    style_fields = styles_section[1][len("Style:"):].split(",")
    event_format = events_section[0][len("Format:"):].split(",")
    assert len(style_fields) == len(style_format) == 23
    assert len(event_format) == 10


def test_ass_style_uses_montserrat_extrabold_and_style_colors():
    style = SubtitleStyle()
    ass = subtitles.build_ass_text(_caption_project(_standard_caption(), style=style))
    style_line = next(line for line in ass.splitlines() if line.startswith("Style:"))
    fields = [field.strip() for field in style_line[len("Style:"):].split(",")]
    assert fields[0] == "Caption"
    assert fields[1] == "Montserrat ExtraBold"
    # Fontsize в ASS = em-пиксели стиля * 1.562 (libass считает Fontsize по win-метрикам шрифта)
    assert fields[2] == "134.33"
    assert subtitles.ass_font_size(86.0) == pytest.approx(134.33, abs=0.01)
    assert fields[3] == "&H00FFFFFF"  # PrimaryColour: белый
    assert fields[4] == "&H004DE3FF"  # SecondaryColour: жёлтый #FFE34D в BGR
    assert fields[5] == "&H00000000"  # обводка: чёрная
    assert fields[6] == "&H80000000"  # тень: полупрозрачная чёрная
    assert fields[7] == "-1"  # Bold
    assert fields[8:11] == ["0", "0", "0"]  # Italic, Underline, StrikeOut
    assert fields[11:15] == ["100", "100", "0", "0"]  # ScaleX, ScaleY, Spacing, Angle
    assert fields[15] == "1"  # BorderStyle: обводка + тень
    assert fields[16] == "6"  # Outline
    assert fields[17] == "2"  # Shadow
    assert fields[18] == "5"  # Alignment (совпадает с \an5)
    assert "Montserrat-ExtraBold" not in ass  # в ASS — имя семейства, не имя файла


def test_ass_events_show_full_phrase_and_highlight_active_word():
    project = _caption_project(_standard_caption())
    rows = _dialogues(subtitles.build_ass_text(project))
    assert len(rows) == 4
    assert [row["start"] for row in rows] == ["0:00:01.00", "0:00:01.20", "0:00:01.45", "0:00:01.75"]
    assert [row["end"] for row in rows] == ["0:00:01.20", "0:00:01.45", "0:00:01.75", "0:00:02.30"]
    assert [row["style"] for row in rows] == ["Caption"] * 4
    assert all(row["layer"] == "0" for row in rows)
    expected_words = ["В", "МИРЕ", "СТАЛО", "ПЛАТНЫМ."]
    for index, row in enumerate(rows):
        text = row["text"]
        assert text.startswith("{\\an5\\pos(540,1420.8)}")
        # вся фраза целиком в каждом событии, с теми же переносами, что у превью
        assert _visible(text).split("\n") == ["В МИРЕ СТАЛО", "ПЛАТНЫМ."]
        assert " ".join(_visible(text).split()) == "В МИРЕ СТАЛО ПЛАТНЫМ."
        # жёлтый ровно один токен — активное слово; после него цвет сброшен в белый
        assert _highlighted(text) == [expected_words[index]]
        assert "\\c&H4DE3FF&" in text
        assert "\\c&HFFFFFF&" in text
        # перенос строки — жёсткий \N (одна строка не шире кадра)
        assert text.count("\\N") == 1


def test_ass_events_are_ordered_contiguous_and_non_overlapping():
    rows = _dialogues(subtitles.build_ass_text(_caption_project(_standard_caption())))
    for previous, current in zip(rows, rows[1:]):
        assert previous["end_cs"] == current["start_cs"]
        assert current["end_cs"] > current["start_cs"]
    assert rows[0]["start_cs"] == 100
    assert rows[-1]["end_cs"] == 230


def test_ass_position_colors_uppercase_and_outline_follow_style():
    style = SubtitleStyle(
        font_size=70.0,
        text_color="#112233",
        highlight_color="#FF0000",
        outline_color="#00FF00",
        outline_width=4.5,
        shadow=1.5,
        uppercase=False,
        position_x=0.25,
        position_y=0.6,
    )
    caption = Caption(3.0, 4.2, "Привет, мир!", _words((3.0, 3.5, "Привет,"), (3.5, 4.2, "мир!")))
    ass = subtitles.build_ass_text(_caption_project(caption, style=style))
    style_fields = [field.strip() for field in next(l for l in ass.splitlines() if l.startswith("Style:"))[len("Style:"):].split(",")]
    assert style_fields[2] == "109.34"  # 70 * 1.562
    assert style_fields[3] == "&H00332211"  # #112233 -> BGR 332211
    assert style_fields[4] == "&H000000FF"  # #FF0000 -> BGR 0000FF
    assert style_fields[5] == "&H0000FF00"  # #00FF00 -> BGR 00FF00
    assert style_fields[6] == "&H8000FF00"  # тень — тот же цвет с альфой 0x80
    assert style_fields[16] == "4.5"
    assert style_fields[17] == "1.5"
    rows = _dialogues(ass)
    assert len(rows) == 2
    for row in rows:
        assert row["text"].startswith("{\\an5\\pos(270,1152)}")
        # uppercase=False — регистр исходника сохранён
        assert _visible(row["text"]) == "Привет, мир!"
    assert _highlighted(rows[0]["text"], "0000FF", "332211") == ["Привет,"]
    assert _highlighted(rows[1]["text"], "0000FF", "332211") == ["мир!"]
    assert "\\c&H0000FF&" in rows[0]["text"]
    assert "\\c&H332211&" in rows[0]["text"]


@pytest.mark.parametrize(
    ("text_color", "style_line_primary"),
    [
        ("#fff", "&H00FFFFFF"),
        ("FFFFFF", "&H00FFFFFF"),
        ("#11223344", "&H00332211"),
        ("не цвет", "&H00FFFFFF"),
        ("#abc", "&H00CCBBAA"),
    ],
)
def test_ass_parses_hex_colors_and_falls_back(text_color, style_line_primary):
    style = SubtitleStyle(text_color=text_color)
    ass = subtitles.build_ass_text(_caption_project(_standard_caption(), style=style))
    style_line = next(line for line in ass.splitlines() if line.startswith("Style:"))
    assert style_line.split(",")[3] == style_line_primary


def test_ass_escapes_braces_and_backslashes():
    caption = Caption(
        0.0,
        1.0,
        r"Код {x}\N и } скобка",
        _words((0.0, 0.5, r"Код {x}\N"), (0.5, 1.0, "и } скобка")),
    )
    style = SubtitleStyle(font_size=60.0)
    rows = _dialogues(subtitles.build_ass_text(_caption_project(caption, style=style)))
    assert rows, "должны быть события"
    expected_tokens = "КОД {X}\\N И } СКОБКА"
    for row in rows:
        text = row["text"]
        # исходный «\» удвоен, а фигурные скобки экранированы — они не становятся тегами
        assert r"\{X\}" in text
        assert r"\\N" in text
        # вне наших override-блоков не осталось неэкранированных фигурных скобок
        outside = re.sub(r"\{\\[^{}]*\}", "", text).replace("\\{", "").replace("\\}", "").replace("\\\\", "")
        assert "{" not in outside and "}" not in outside
        assert " ".join(_visible(text).split()) == expected_tokens
        # литеральный «\N» из текста остался внутри строки, а переносы — только
        # те, что дал общий helper wrap_caption_lines (по ширине)
        assert "{X}\\N" in _visible(text)
        assert _visible(text).split("\n") == subtitles.wrap_caption_lines(caption.text, style)
    # активное слово со скобками подсвечивается как обычно (по токенам)
    assert _highlighted(rows[0]["text"]) == ["КОД", r"\{X\}\\N"]
    assert _highlighted(rows[1]["text"]) == ["И", r"\}", "СКОБКА"]


def test_ass_escaped_backslash_n_is_not_a_line_break():
    caption = Caption(0.0, 1.0, r"тест \N конец", _words((0.0, 1.0, r"тест \N конец")))
    rows = _dialogues(subtitles.build_ass_text(_caption_project(caption, style=SubtitleStyle(font_size=40.0))))
    assert len(rows) == 1
    assert _visible(rows[0]["text"]) == "ТЕСТ \\N КОНЕЦ"
    # литеральный «\N» из текста остался в строке (удвоенная косая черта),
    # а не превратился в перенос: жёстких переносов \N в событии нет
    assert "\\N" not in rows[0]["text"].replace("\\\\N", "")


@pytest.mark.parametrize("case", ["global_off", "clip_off", "music_clip"])
def test_ass_has_no_events_when_subtitles_disabled(case):
    if case == "global_off":
        project = _caption_project(_standard_caption(), project_kwargs={"subtitles_enabled": False})
    elif case == "clip_off":
        project = _caption_project(_standard_caption(), clip_kwargs={"captions_enabled": False})
    else:
        # project.add_audio() для музыки по умолчанию выключает субтитры клипа
        project = Project()
        clip = add_audio(project, "music.wav", 20.0, kind="music")
        clip.captions = [_standard_caption()]
        assert clip.captions_enabled is False
    ass = subtitles.build_ass_text(project)
    assert "Dialogue:" not in ass
    assert "[Events]" in ass
    assert "[V4+ Styles]" in ass
    assert ass.rstrip().endswith("Effect, Text")


def test_ass_caption_without_words_is_one_white_event():
    caption = Caption(1.0, 2.5, "Без слов")
    rows = _dialogues(subtitles.build_ass_text(_caption_project(caption)))
    assert len(rows) == 1
    assert rows[0]["start"] == "0:00:01.00"
    assert rows[0]["end"] == "0:00:02.50"
    assert _visible(rows[0]["text"]) == "БЕЗ СЛОВ"
    assert _highlighted(rows[0]["text"]) == []
    assert "\\c&H4DE3FF&" not in rows[0]["text"]


def test_ass_gap_events_keep_phrase_visible_without_highlight():
    caption = Caption(0.0, 1.0, "Раз два", _words((0.1, 0.4, "Раз"), (0.6, 0.9, "два")))
    rows = _dialogues(subtitles.build_ass_text(_caption_project(caption, style=SubtitleStyle(font_size=70.0))))
    assert [(row["start"], row["end"]) for row in rows] == [
        ("0:00:00.00", "0:00:00.10"),
        ("0:00:00.10", "0:00:00.40"),
        ("0:00:00.40", "0:00:00.60"),
        ("0:00:00.60", "0:00:00.90"),
        ("0:00:00.90", "0:00:01.00"),
    ]
    assert [_highlighted(row["text"]) for row in rows] == [[], ["РАЗ"], [], ["ДВА"], []]
    for row in rows:
        assert " ".join(_visible(row["text"]).split()) == "РАЗ ДВА"


def test_ass_maps_source_time_to_timeline_with_trim_and_track_offset():
    caption = Caption(
        1.5,
        7.0,
        "Раз два три",
        _words((1.5, 2.4, "Раз"), (2.4, 6.4, "два"), (6.4, 7.0, "три")),
    )
    project = Project()
    project.audio_clips.append(AudioClip(path="a.wav", title="A", source_duration=2.0, captions_enabled=False))
    project.audio_clips.append(
        AudioClip(
            path="b.wav",
            title="B",
            source_duration=10.0,
            in_point=2.0,
            out_point=8.0,
            captions=[caption],
        )
    )
    rows = _dialogues(subtitles.build_ass_text(project))
    assert [(row["start"], row["end"]) for row in rows] == [
        ("0:00:02.00", "0:00:02.40"),
        ("0:00:02.40", "0:00:06.40"),
        ("0:00:06.40", "0:00:07.00"),
    ]
    assert [_highlighted(row["text"]) for row in rows] == [["РАЗ"], ["ДВА"], ["ТРИ"]]
    for row in rows:
        assert " ".join(_visible(row["text"]).split()) == "РАЗ ДВА ТРИ"


def test_ass_trims_phrase_to_visible_words_when_clip_cuts_caption():
    caption = Caption(
        1.5,
        7.0,
        "Раз два три",
        _words((1.5, 1.9, "Раз"), (2.4, 6.4, "два"), (6.4, 7.0, "три")),
    )
    clip = AudioClip(
        path="b.wav",
        title="B",
        source_duration=10.0,
        in_point=2.0,
        out_point=6.8,
        captions=[caption],
    )
    rows = _dialogues(subtitles.build_ass_text(Project(audio_clips=[clip])))
    # «Раз» целиком остался за in_point=2.0 и в клип не попал — фраза строится из видимых слов
    assert [_highlighted(row["text"]) for row in rows] == [[], ["ДВА"], ["ТРИ"]]
    assert [(row["start"], row["end"]) for row in rows] == [
        ("0:00:00.00", "0:00:00.40"),
        ("0:00:00.40", "0:00:04.40"),
        ("0:00:04.40", "0:00:04.80"),
    ]
    for row in rows:
        assert " ".join(_visible(row["text"]).split()) == "ДВА ТРИ"


def test_ass_timestamps_use_centiseconds_and_hours():
    caption = Caption(3661.234, 3661.996, "Час", _words((3661.234, 3661.996, "Час")))
    clip = AudioClip(path="long.wav", title="Длинное", source_duration=4000.0, captions=[caption])
    rows = _dialogues(subtitles.build_ass_text(Project(audio_clips=[clip])))
    assert len(rows) == 1
    assert rows[0]["start"] == "1:01:01.23"
    assert rows[0]["end"] == "1:01:02.00"


def test_ass_skips_sub_centisecond_words_and_merges_white_intervals():
    caption = Caption(
        0.0,
        0.5,
        "Раз два",
        _words((0.1, 0.104, "Раз"), (0.2, 0.5, "два")),
    )
    rows = _dialogues(subtitles.build_ass_text(_caption_project(caption, style=SubtitleStyle(font_size=60.0))))
    assert all(row["end_cs"] > row["start_cs"] for row in rows)
    assert [(row["start"], row["end"]) for row in rows] == [
        ("0:00:00.00", "0:00:00.20"),
        ("0:00:00.20", "0:00:00.50"),
    ]
    assert [_highlighted(row["text"]) for row in rows] == [[], ["ДВА"]]


def test_ass_uses_the_same_line_breaks_as_wrap_helper():
    style = SubtitleStyle(font_size=60.0, max_words=2)
    caption = Caption(
        0.0,
        2.0,
        "один два три четыре пять",
        _words((0.0, 0.4, "один"), (0.4, 0.8, "два"), (0.8, 1.2, "три"), (1.2, 1.6, "четыре"), (1.6, 2.0, "пять")),
    )
    rows = _dialogues(subtitles.build_ass_text(_caption_project(caption, style=style)))
    expected_lines = subtitles.wrap_caption_lines(caption.text, style)
    assert expected_lines == ["ОДИН ДВА", "ТРИ ЧЕТЫРЕ", "ПЯТЬ"]
    assert len(rows) == 5
    for row in rows:
        assert _visible(row["text"]).split("\n") == expected_lines
        assert row["text"].count("\\N") == 2


def test_build_ass_roundtrip_of_make_captions_with_transcription_like_input():
    raw = _words_dicts(
        (0.0, 0.26, "Сны,"),
        (0.34, 0.48, "конечно,"),
        (0.68, 0.82, "были"),
        (0.82, 1.04, "такие"),
        (1.04, 1.48, "себе."),
        (1.64, 1.72, "Но"),
        (1.72, 2.02, "благо,"),
        (2.14, 2.26, "сон,"),
        (2.34, 2.46, "где"),
        (2.46, 2.56, "я"),
        (2.56, 2.62, "с"),
        (2.62, 3.08, "динозавром"),
    )
    captions = subtitles.make_captions(raw)
    clip = AudioClip(path="voice.wav", title="Озвучка", source_duration=5.0, captions=captions)
    project = Project(audio_clips=[clip])
    ass = subtitles.build_ass_text(project)
    rows = _dialogues(ass)
    assert rows
    # каждое слово из всех фраз стало событием с полной фразой
    highlighted = [match[0] for row in rows if (match := _highlighted(row["text"]))]
    assert len(highlighted) == sum(len(c.words) for c in captions) == 12
    assert highlighted[:4] == ["СНЫ,", "КОНЕЧНО,", "БЫЛИ", "ТАКИЕ"]
    # первая фраза — как в реальной расшифровке фрагмента образца
    assert captions[0].text == "Сны, конечно, были такие"
    first = [row for row in rows if row["start_cs"] < 104]
    # 4 события слов + 2 паузы без подсветки (0.26–0.34 и 0.48–0.68)
    assert len(first) == 6
    assert [_highlighted(row["text"]) for row in first] == [["СНЫ,"], [], ["КОНЕЧНО,"], [], ["БЫЛИ"], ["ТАКИЕ"]]
    for row in first:
        assert _visible(row["text"]).split("\n") == ["СНЫ, КОНЕЧНО,", "БЫЛИ ТАКИЕ"]
    # ни одно событие не выходит за пределы таймлайна и не имеет нулевой длины
    for row in rows:
        assert 0 <= row["start_cs"] < row["end_cs"] <= 308 + 1


# ============================ transcribe_clip (mock) ============================


class _FakeWhisperWord:
    def __init__(self, word: str, start: float, end: float):
        self.word = word
        self.start = start
        self.end = end
        self.probability = 0.9


class _FakeWhisperSegment:
    def __init__(self, words: list[_FakeWhisperWord]):
        self.words = words
        self.start = words[0].start
        self.end = words[-1].end


class _FakeWhisperModel:
    def __init__(self, segments):
        self._segments = list(segments)
        self.calls: list[tuple[object, dict]] = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return iter(self._segments), SimpleNamespace(language="ru", language_probability=0.99)


def test_transcribe_clip_shifts_timestamps_and_reports_progress(tmp_path, monkeypatch):
    _require_ffmpeg()
    source = tmp_path / "source.wav"
    _write_sine_wav(source, 3.0)
    clip = AudioClip(path=str(source), title="Тест", source_duration=3.0, in_point=0.5, out_point=1.7)
    model = _FakeWhisperModel(
        [
            _FakeWhisperSegment(
                [
                    _FakeWhisperWord(" Раз", 0.10, 0.30),
                    _FakeWhisperWord(" два.", 0.30, 0.55),
                    _FakeWhisperWord(" Три", 0.80, 0.95),
                ]
            )
        ]
    )
    monkeypatch.setattr(subtitles, "_get_model", lambda: model)
    seen: list[float] = []
    captions = subtitles.transcribe_clip(clip, progress=seen.append)
    assert [c.text for c in captions] == ["Раз два.", "Три"]
    assert [(round(c.start, 3), round(c.end, 3)) for c in captions] == [(0.6, 1.05), (1.3, 1.45)]
    assert [[w.text for w in c.words] for c in captions] == [["Раз", "два."], ["Три"]]
    assert all(clip.in_point - 1e-6 <= c.start < c.end <= clip.out_point + 1e-6 for c in captions)

    audio, kwargs = model.calls[0]
    assert kwargs["word_timestamps"] is True
    assert kwargs["language"] is None  # автоопределение, когда язык не задан
    assert kwargs["task"] == "transcribe"
    assert kwargs["vad_filter"] is False
    # в модель уходит numpy-массив извлечённого wav 16 кГц, а не путь (av 19 несовместим)
    assert isinstance(audio, object) and not isinstance(audio, (str, bytes, Path))
    assert getattr(audio, "dtype", None) is not None and str(audio.dtype) == "float32"
    assert audio.ndim == 1
    assert abs(audio.size / 16000.0 - (clip.out_point - clip.in_point)) < 0.05
    assert float(abs(audio).max()) > 0.05

    assert seen, "progress должен вызываться"
    assert seen[0] == pytest.approx(0.0)
    assert seen[-1] == pytest.approx(1.0)
    assert all(0.0 <= value <= 1.0 for value in seen)
    assert all(later >= earlier for earlier, later in zip(seen, seen[1:]))


def test_transcribe_clip_passes_language_and_empty_means_auto(tmp_path, monkeypatch):
    _require_ffmpeg()
    source = tmp_path / "source.wav"
    _write_sine_wav(source, 1.5)
    clip = AudioClip(path=str(source), title="Тест", source_duration=1.5, in_point=0.0, out_point=1.0)
    model = _FakeWhisperModel([_FakeWhisperSegment([_FakeWhisperWord(" Да.", 0.1, 0.5)])])
    monkeypatch.setattr(subtitles, "_get_model", lambda: model)
    captions = subtitles.transcribe_clip(clip, language="ru")
    assert [c.text for c in captions] == ["Да."]
    assert model.calls[0][1]["language"] == "ru"
    subtitles.transcribe_clip(clip, language="  ")
    assert model.calls[1][1]["language"] is None
    assert len(model.calls) == 2


def test_transcribe_clip_segment_without_words_returns_empty(tmp_path, monkeypatch):
    _require_ffmpeg()
    source = tmp_path / "source.wav"
    _write_sine_wav(source, 1.5)
    clip = AudioClip(path=str(source), title="Тест", source_duration=1.5, in_point=0.2, out_point=1.2)
    segment = SimpleNamespace(words=None, start=0.0, end=1.0)
    model = _FakeWhisperModel([segment])
    monkeypatch.setattr(subtitles, "_get_model", lambda: model)
    assert subtitles.transcribe_clip(clip) == []


def test_transcribe_clip_missing_source_raises_filenotfound(tmp_path):
    clip = AudioClip(path=str(tmp_path / "нет-такого-файла.wav"), title="Нет", source_duration=2.0)
    with pytest.raises(FileNotFoundError):
        subtitles.transcribe_clip(clip)


def test_transcribe_clip_too_short_interval_returns_empty_without_model(tmp_path):
    clip = AudioClip(path=str(tmp_path / "x.wav"), title="x", source_duration=2.0)
    clip.in_point = 1.0
    clip.out_point = 1.005
    assert subtitles.transcribe_clip(clip) == []


def test_model_cache_loads_once_and_clear_resets(tmp_path, monkeypatch):
    model_dir = tmp_path / "faster-whisper-small"
    model_dir.mkdir()
    monkeypatch.setattr(paths, "find_whisper_model", lambda: model_dir)
    created: list[tuple[str, dict]] = []

    class FakeModel:
        def __init__(self, path, **kwargs):
            created.append((path, kwargs))

    monkeypatch.setattr(subtitles, "_whisper_model_class", lambda: FakeModel)
    subtitles.clear_model_cache()
    try:
        first = subtitles._get_model()
        second = subtitles._get_model()
        assert first is second
        assert len(created) == 1
        path_arg, kwargs = created[0]
        assert Path(path_arg) == model_dir
        assert kwargs["device"] == "cpu"
        assert kwargs["compute_type"] == "int8"
        subtitles.clear_model_cache()
        third = subtitles._get_model()
        assert third is not first
        assert len(created) == 2
    finally:
        subtitles.clear_model_cache()


# ============================ реальное распознавание речи ============================


def _sapi_wav(tmp_path: Path, text: str) -> Path | None:
    """Синтезировать русскую речь голосом Windows SAPI во временный WAV."""
    if sys.platform != "win32":
        return None
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        return None
    wav = tmp_path / "sapi-speech.wav"
    script = tmp_path / "speak.ps1"
    quoted = str(wav).replace("'", "''")
    script.write_text(
        "\n".join(
            [
                "Add-Type -AssemblyName System.Speech",
                "$ErrorActionPreference = 'Stop'",
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
                "$ru = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'ru*' } | Select-Object -First 1",
                "if (-not $ru) { exit 3 }",
                "$s.SelectVoice($ru.VoiceInfo.Name)",
                f"$s.SetOutputToWaveFile('{quoted}')",
                f"$s.Speak('{text}')",
                "$s.Dispose()",
            ]
        )
        + "\n",
        encoding="utf-8-sig",
    )
    try:
        proc = subprocess.run(
            [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not wav.is_file() or wav.stat().st_size < 1000:
        return None
    return wav


def test_real_transcription_of_synth_speech(tmp_path):
    """Реальное распознавание короткой синтезированной фразы (SAPI + faster-whisper)."""
    _require_whisper_runtime()
    _require_ffmpeg()
    wav = _sapi_wav(tmp_path, "Привет, мир! Это проверка субтитров.")
    if wav is None:
        pytest.skip("Windows SAPI с русским голосом недоступен — реальная речь не синтезирована")
    with wave.open(str(wav), "rb") as wav_file:
        duration = wav_file.getnframes() / float(wav_file.getframerate())
    assert duration > 0.5
    clip = AudioClip(path=str(wav), title="SAPI", source_duration=duration)
    captions = subtitles.transcribe_clip(clip, language="ru")
    assert captions, "речь синтезирована, но не распознана"
    assert all(isinstance(c, Caption) and c.words for c in captions)
    assert all(-1e-6 <= c.start < c.end <= duration + 0.06 for c in captions)
    assert all(-1e-6 <= w.start <= w.end <= duration + 0.06 for c in captions for w in c.words)
    text = " ".join(c.text for c in captions).lower()
    assert any("а" <= ch <= "я" or ch == "ё" for ch in text), f"ожидалась русская речь, получено: {text!r}"
    assert any(word in text for word in ("привет", "мир", "это", "проверка", "субтитр")), text
    # ASS из результата распознавания собирается и содержит события
    clip.captions = captions
    ass = subtitles.build_ass_text(Project(audio_clips=[clip]))
    assert "Dialogue:" in ass


@pytest.mark.skipif(not SAMPLE_VIDEO.is_file(), reason="нет образца пользователя для интеграционной проверки")
def test_real_transcription_of_sample_video_fragment():
    """Фрагмент 9–16 с образца: русская речь распознаётся, времена — в координатах файла."""
    _require_whisper_runtime()
    _require_ffmpeg()
    clip = AudioClip(
        path=str(SAMPLE_VIDEO),
        title="образец",
        source_duration=57.233333,
        in_point=9.0,
        out_point=16.0,
    )
    captions = subtitles.transcribe_clip(clip, language="ru")
    assert len(captions) >= 3
    assert all(9.0 - 1e-6 <= c.start < c.end <= 16.0 + 1e-6 for c in captions)
    assert all(9.0 - 1e-6 <= w.start <= w.end <= 16.0 + 1e-6 for c in captions for w in c.words)
    # слова идут по порядку и не перекрывают друг друга (после ремонта нулевых длительностей)
    for caption in captions:
        for previous, current in zip(caption.words, caption.words[1:]):
            assert previous.start <= current.start
    text = " ".join(c.text for c in captions).lower()
    assert any(word in text for word in ("динозавр", "играл", "скидк", "кухн", "сон")), text
    # без ручного языка автоопределение тоже даёт русский текст
    auto = subtitles.transcribe_clip(clip)
    assert " ".join(c.text for c in auto).lower() == text


# ============================ реальный рендер libass ============================


def _run_ass_frame(ffmpeg: Path, workdir: Path, t: float, ass_name: str = "subs.ass", fonts: str | None = "fonts"):
    png = workdir / f"frame_{str(t).replace('.', '_')}.png"
    vf = f"ass={ass_name}" + (f":fontsdir={fonts}" if fonts else "")
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "verbose",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x101820:s=1080x1920:d=5:r=30",
        "-vf",
        vf,
        "-ss",
        f"{t}",
        "-frames:v",
        "1",
        str(png),
    ]
    proc = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc, png


def _bright_masks(png: Path):
    """Маски белых и жёлтых пикселей кадра (numpy int16-массивы)."""
    Image = pytest.importorskip("PIL.Image")
    np = pytest.importorskip("numpy")
    image = Image.open(png).convert("RGB")
    assert image.size == (1080, 1920)
    arr = np.asarray(image).astype("int16")
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    white = (r > 215) & (g > 215) & (b > 205)
    yellow = (r > 200) & (g > 170) & (b < 150) & ((r - b) > 80)
    return white, yellow


def test_libass_renders_montserrat_extrabold_from_fontsdir(tmp_path):
    ffmpeg = _require_ffmpeg()
    project = _caption_project(_standard_caption())
    (tmp_path / "subs.ass").write_text(subtitles.build_ass_text(project), encoding="utf-8")
    fonts_dir = tmp_path / "fonts"
    fonts_dir.mkdir()
    shutil.copy2(subtitles.font_path(), fonts_dir / subtitles.font_path().name)

    # В 2.0 с активно последнее слово «ПЛАТНЫМ.» — оно на второй строке и жёлтое.
    proc, png = _run_ass_frame(ffmpeg, tmp_path, 2.0)
    assert proc.returncode == 0, (proc.stderr or "")[-1500:]
    assert png.is_file() and png.stat().st_size > 1000
    stderr = proc.stderr
    fontselect = [line for line in stderr.splitlines() if "fontselect" in line]
    assert fontselect, "libass не сообщил о выборе шрифта — проверьте -loglevel verbose"
    assert any("Montserrat-ExtraBold" in line for line in fontselect), fontselect
    assert not any("Arial" in line for line in fontselect), fontselect
    assert any("Loading font file" in line and "Montserrat-ExtraBold.ttf" in line for line in stderr.splitlines())

    white, yellow = _bright_masks(png)
    white_count = int(white.sum())
    yellow_count = int(yellow.sum())
    assert white_count > 500, f"белый текст не отрисован (white={white_count})"
    assert yellow_count > 200, f"жёлтое активное слово не отрисовано (yellow={yellow_count})"
    ys, xs = yellow.nonzero()
    wy, wx = white.nonzero()
    # обе строки внутри кадра, ничего не срезано краем
    assert xs.min() >= 2 and xs.max() <= 1077
    assert ys.min() >= 2 and ys.max() <= 1917
    assert wy.min() >= 2 and wy.max() <= 1917
    # «ПЛАТНЫМ.» — вторая строка, ниже первой белой строки
    assert ys.min() > wy.min()
    assert ys.min() > wy.max() - 3
    # по горизонтали слово почти по центру нижней строки
    assert abs((int(xs.min()) + int(xs.max())) / 2 - 540) < 40

    # В 1.1 с жёлтое первое слово «В» — в начале первой строки
    proc1, png1 = _run_ass_frame(ffmpeg, tmp_path, 1.1)
    assert proc1.returncode == 0
    white1, yellow1 = _bright_masks(png1)
    y1, x1 = yellow1.nonzero()
    w1, wx1 = white1.nonzero()
    assert int(yellow1.sum()) > 100
    assert x1.min() < 300, "активное слово «В» должно быть у левого края строки"
    assert y1.max() < w1.max(), "«В» — на первой строке, белый текст доходит до второй"

    # В 2.8 с субтитров уже нет: ни белых, ни жёлтых пикселей
    proc2, png2 = _run_ass_frame(ffmpeg, tmp_path, 2.8)
    assert proc2.returncode == 0
    white2, yellow2 = _bright_masks(png2)
    assert int(white2.sum()) == 0 and int(yellow2.sum()) == 0


def test_libass_renders_empty_ass_without_errors(tmp_path):
    ffmpeg = _require_ffmpeg()
    (tmp_path / "subs.ass").write_text(subtitles.build_ass_text(Project()), encoding="utf-8")
    proc, png = _run_ass_frame(ffmpeg, tmp_path, 1.0, fonts=None)
    assert proc.returncode == 0, (proc.stderr or "")[-1000:]
    assert png.is_file() and png.stat().st_size > 500
