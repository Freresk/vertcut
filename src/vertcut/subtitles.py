r"""Субтитры VertCut: распознавание речи, разбивка на фразы и генерация ASS.

Модуль не зависит от Qt: им пользуются и движок экспорта (media.py), и UI.

Договорённости:
* Субтитры клипа хранятся в координатах исходного файла (``AudioClip.captions``).
* ``transcribe_clip()`` извлекает ffmpeg'ом только интервал ``in_point..out_point``
  во временный WAV 16 кГц/моно, распознаёт его faster-whisper (CPU, int8,
  word timestamps) и сдвигает таймкоды обратно в координаты исходника.
* ``make_captions()`` группирует слова в короткие фразы (по умолчанию до 4 слов,
  24 символов и 2.8 с) по паузам, знакам конца предложения и длине.
* ``build_ass_text(project)`` — ASS 1080x1920 для libass: крупный
  Montserrat ExtraBold, ЗАГЛАВНЫЕ, белые слова и жёлтое активное слово,
  чёрная обводка и тень. На каждое слово приходится отдельное событие: в нём
  показана вся фраза, а активное слово выделено цветом.

Размер шрифта. ``SubtitleStyle.font_size`` — это em-пиксели кадра (как в
Qt-превью и Pillow). libass трактует ``Fontsize`` иначе: как высоту по
вертикальным метрикам шрифта (у Montserrat ExtraBold winAscent+winDescent =
1562/1000 em). Поэтому в ASS пишется ``Fontsize = font_size * 1.562``
(например, 86 -> 134.33): тогда экспорт по размеру букв совпадает с превью
и с образцом (≈80 em-пикселей на кадре 1080x1920).

Переносы строк считаются один раз — по ширине в пикселях кадра (строка до
1060 px из 1080) с учётом регистра — и вставляются в ASS жёсткими «\N»
(``WrapStyle: 2``). Qt-превью, вызывающее ``wrap_caption_lines()`` или
``wrap_caption_tokens()``, получает те же переносы, что и экспорт.
"""
from __future__ import annotations

import math
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import paths
from .project import AudioClip, Caption, CaptionWord, Project, SubtitleStyle

# ------------------------- константы формата -------------------------

ASS_WIDTH = 1080
ASS_HEIGHT = 1920
FONT_NAME = "Montserrat ExtraBold"
FONT_FILE_NAME = "Montserrat-ExtraBold.ttf"
CAPTION_STYLE_NAME = "Caption"

#: Пауза между словами (сек.), начиная с которой слова попадают в разные фразы.
CAPTION_PAUSE = 0.35
#: Минимальная длительность слова: whisper иногда отдаёт нулевые интервалы.
MIN_WORD_DURATION = 0.05
#: Максимальная ширина строки субтитра в пикселях кадра 1080x1920 (с запасом
#: на обводку 6 px и тень 2 px: 1060 + 2*(6+2) = 1076 < 1080).
MAX_LINE_WIDTH = 1060.0
#: Во сколько раз Fontsize libass больше em-пикселей Montserrat ExtraBold.
#: Используется, если не удалось прочитать метрики TTF (значение из калибровки).
ASS_FONT_SIZE_FALLBACK = 1.562

_SENTENCE_END = ".!?…;:"
_CLOSERS = "\"'»”’)]}"


# ------------------------- вспомогательные -------------------------


def font_path() -> Path:
    """Путь к шрифту субтитров (Montserrat ExtraBold) в assets/fonts."""
    return paths.FONTS_DIR / FONT_FILE_NAME


def _fmt_number(value: Any) -> str:
    """Короткая запись числа для ASS: 86.0 -> «86», 1420.80 -> «1420.8»."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if not math.isfinite(number):
        number = 0.0
    text = f"{number:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _rgb(color: Any, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    """Разобрать цвет вида #RRGGBB / #RGB / #RRGGBBAA в (r, g, b)."""
    text = str(color or "").strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) >= 6:
        try:
            return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
        except ValueError:
            pass
    return fallback


def _ass_bgr(color: Any, fallback: tuple[int, int, int]) -> str:
    """Цвет в формате ASS: &HBBGGRR (без префикса &H — его добавляет вызывающий)."""
    r, g, b = _rgb(color, fallback)
    return f"{b:02X}{g:02X}{r:02X}"


def _font_size_factor() -> float:
    """Fontsize libass / em-пиксели для Montserrat ExtraBold (≈1.562).

    libass масштабирует шрифт по winAscent+winDescent из таблицы OS/2.
    Значение читается из TTF, чтобы не быть магической константой.
    """
    global _FONT_SIZE_FACTOR
    if _FONT_SIZE_FACTOR is None:
        factor = ASS_FONT_SIZE_FALLBACK
        try:
            data = font_path().read_bytes()
            num_tables = struct.unpack_from(">H", data, 4)[0]
            tables: dict[bytes, int] = {}
            for index in range(num_tables):
                tag, _checksum, offset, _length = struct.unpack_from(">4sIII", data, 12 + index * 16)
                tables[tag] = offset
            head = tables[b"head"]
            os2 = tables[b"OS/2"]
            units_per_em = struct.unpack_from(">H", data, head + 18)[0]
            win_ascent, win_descent = struct.unpack_from(">HH", data, os2 + 74)
            if units_per_em > 0 and win_ascent + win_descent > 0:
                factor = (win_ascent + win_descent) / float(units_per_em)
        except Exception:
            factor = ASS_FONT_SIZE_FALLBACK
        _FONT_SIZE_FACTOR = factor
    return _FONT_SIZE_FACTOR


_FONT_SIZE_FACTOR: float | None = None


def ass_font_size(font_size: float) -> float:
    """Перевести em-пиксели SubtitleStyle.font_size в Fontsize для libass."""
    return round(float(font_size) * _font_size_factor(), 2)


# ------------------------- измерение и перенос строк -------------------------

_MEASURE_FONTS: dict[float, Any] = {}

_ESTIMATE_NARROW = set("IJL1!.,:;'|il()-")
_ESTIMATE_WIDE = set("MWШЩЖЮМФЖШЩmwжюшщфы")


def _estimate_text_width(text: str, size: float) -> float:
    """Грубая оценка ширины, если Pillow недоступен (1 em ≈ 0.68 для заглавных)."""
    total = 0.0
    for ch in text:
        if ch == " ":
            total += 0.26
        elif ch in _ESTIMATE_NARROW:
            total += 0.34
        elif ch in _ESTIMATE_WIDE:
            total += 0.90
        elif ch in "—–":
            total += 0.55
        else:
            total += 0.68
    return total * float(size)


def _measure_font(size: float):
    """Шрифт Pillow для замера ширины строк в em-пикселях (или None)."""
    key = round(float(size), 2)
    if key in _MEASURE_FONTS:
        return _MEASURE_FONTS[key]
    font = None
    try:
        from PIL import ImageFont  # Pillow — необязательная зависимость

        font = ImageFont.truetype(str(font_path()), max(1.0, key))
    except Exception:
        font = None
    _MEASURE_FONTS[key] = font
    return font


class _LineMeasurer:
    """Ширина строки в пикселях кадра: Pillow по TTF, иначе приблизительно."""

    def __init__(self, size: float) -> None:
        self.size = float(size)
        self._font = _measure_font(self.size)
        self._cache: dict[str, float] = {}

    def width(self, text: str) -> float:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        if self._font is not None:
            try:
                value = float(self._font.getlength(text))
            except Exception:
                value = _estimate_text_width(text, self.size)
        else:
            value = _estimate_text_width(text, self.size)
        self._cache[text] = value
        return value


def wrap_caption_tokens(tokens: Sequence[str], style: SubtitleStyle) -> list[list[int]]:
    """Разбить токены фразы на строки так же, как это сделает build_ass_text.

    Возвращает индексы исходных токенов по строкам (токены с пробелами внутри
    не ожидаются). Перенос по пиксельной ширине Montserrat ExtraBold в
    em-пикселях кадра (строка — не шире 1060 px из 1080) и не более
    ``style.max_words`` слов в строке; регистр учитывается (uppercase).
    Именно этот helper вызывают и build_ass_text, и Qt-превью.
    """
    visible = [(index, str(token).strip()) for index, token in enumerate(tokens)]
    visible = [(index, token) for index, token in visible if token]
    if not visible:
        return []
    upper = bool(getattr(style, "uppercase", True))
    display = [(index, token.upper() if upper else token) for index, token in visible]
    max_words: int | None
    try:
        max_words = max(1, int(getattr(style, "max_words", 4)))
    except (TypeError, ValueError):
        max_words = None
    measurer = _LineMeasurer(float(style.font_size))
    space = measurer.width(" ")
    lines: list[list[int]] = []
    current: list[int] = []
    current_width = 0.0
    for index, token in display:
        token_width = measurer.width(token)
        too_wide = bool(current) and current_width + space + token_width > MAX_LINE_WIDTH
        too_many_words = bool(current) and max_words is not None and len(current) >= max_words
        if too_wide or too_many_words:
            lines.append(current)
            current = []
            current_width = 0.0
        if current:
            current_width += space + token_width
        else:
            current_width = token_width
        current.append(index)
    if current:
        lines.append(current)
    return lines


def wrap_caption_lines(text: str, style: SubtitleStyle) -> list[str]:
    """Строки субтитра для Qt-превью — те же переносы, что и в ASS-экспорте.

    Текст переводится в верхний регистр, если ``style.uppercase``; строки
    подбираются по ширине в пикселях кадра 1080x1920 (до 1060 px). Пробелы и
    переводы строк во входном тексте нормализуются.
    """
    tokens = str(text or "").split()
    if not tokens:
        return []
    if bool(getattr(style, "uppercase", True)):
        tokens = [token.upper() for token in tokens]
    groups = wrap_caption_tokens(tokens, style)
    return [" ".join(tokens[index] for index in group) for group in groups]


# ------------------------- группировка слов в фразы -------------------------


def _coerce_word(raw: Any) -> tuple[float, float, str] | None:
    """Принять слово из faster-whisper (dict/объект), CaptionWord или кортеж."""
    start: Any = None
    end: Any = None
    text: Any = ""
    if isinstance(raw, CaptionWord):
        start, end, text = raw.start, raw.end, raw.text
    elif isinstance(raw, dict):
        text = raw.get("word") or raw.get("text") or ""
        start = raw.get("start", raw.get("begin", 0.0))
        end = raw.get("end", start)
    elif isinstance(raw, (tuple, list)) and len(raw) >= 3:
        start, end, text = raw[0], raw[1], raw[2]
    else:
        text = getattr(raw, "word", None) or getattr(raw, "text", None) or ""
        start = getattr(raw, "start", 0.0)
        end = getattr(raw, "end", start)
    text = " ".join(str(text or "").split())
    if not text:
        return None
    try:
        start_f = max(0.0, float(start))
        end_f = max(0.0, float(end))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start_f) and math.isfinite(end_f)):
        return None
    if end_f < start_f:
        end_f = start_f
    return start_f, end_f, text


def _normalise_words(raw_words: Iterable[Any]) -> list[CaptionWord]:
    """Отсортировать слова, вычистить пустые, починить нулевую длительность.

    Слова без единой буквы/цифры (тире, многоточие) приклеиваются к соседнему
    слову, чтобы не становиться отдельным субтитром.
    """
    if raw_words is None:
        return []
    coerced: list[tuple[float, float, str]] = []
    for raw in raw_words:
        item = _coerce_word(raw)
        if item is not None:
            coerced.append(item)
    coerced.sort(key=lambda word: (word[0], word[1]))

    words: list[CaptionWord] = []
    pending_prefix: list[str] = []
    pending_start: float | None = None
    for start, end, text in coerced:
        if end - start < MIN_WORD_DURATION:
            end = start + MIN_WORD_DURATION
        if not any(ch.isalnum() for ch in text):
            if words:
                words[-1].text = f"{words[-1].text} {text}"
                words[-1].end = max(words[-1].end, end)
            else:
                pending_prefix.append(text)
                pending_start = start if pending_start is None else min(pending_start, start)
            continue
        if pending_prefix:
            text = " ".join([*pending_prefix, text])
            if pending_start is not None:
                start = min(start, pending_start)
            pending_prefix = []
            pending_start = None
        words.append(CaptionWord(start=start, end=end, text=text))
    return words


def _ends_sentence(text: str) -> bool:
    """Слово завершает предложение (с учётом закрывающих кавычек/скобок)."""
    stripped = str(text).rstrip()
    while stripped and stripped[-1] in _CLOSERS:
        stripped = stripped[:-1]
    return bool(stripped) and stripped[-1] in _SENTENCE_END


def _caption_from_group(group: Sequence[CaptionWord]) -> Caption:
    return Caption(
        start=float(group[0].start),
        end=float(group[-1].end),
        text=" ".join(word.text for word in group),
        words=[CaptionWord(start=word.start, end=word.end, text=word.text) for word in group],
    )


def make_captions(
    raw_words: Iterable[Any],
    max_words: int = 4,
    max_chars: int = 24,
    max_duration: float = 2.8,
) -> list[Caption]:
    """Сгруппировать слова в короткие фразы-субтитры.

    Новая фраза начинается, если:
    * пауза перед словом ≥ CAPTION_PAUSE;
    * предыдущее слово завершило предложение (., !, ?, … ; :);
    * во фразе уже max_words слов;
    * её текст стал бы длиннее max_chars символов (одиночное длинное слово
      остаётся отдельной фразой);
    * её длительность с новым словом превысила бы max_duration секунд.

    ``raw_words`` — слова faster-whisper (dict с ``word``/``text``, start, end),
    объекты CaptionWord или кортежи (start, end, text). Возвращаются Caption
    с CaptionWord; время — как у входа.
    """
    max_words_i = max(1, int(max_words))
    max_chars_i = max(1, int(max_chars))
    max_duration_f = max(0.1, float(max_duration))

    words = _normalise_words(raw_words)
    captions: list[Caption] = []
    group: list[CaptionWord] = []
    for word in words:
        if group:
            previous = group[-1]
            candidate = " ".join([*(w.text for w in group), word.text])
            pause = (word.start - previous.end) >= CAPTION_PAUSE
            too_long = len(candidate) > max_chars_i
            too_slow = (word.end - group[0].start) > max_duration_f
            if (
                len(group) >= max_words_i
                or too_long
                or too_slow
                or pause
                or _ends_sentence(previous.text)
            ):
                captions.append(_caption_from_group(group))
                group = []
        group.append(CaptionWord(start=word.start, end=word.end, text=word.text))
    if group:
        captions.append(_caption_from_group(group))
    return captions


# ------------------------- распознавание речи -------------------------

_MODEL_LOCK = threading.Lock()
_TRANSCRIBE_LOCK = threading.Lock()
#: Кэш загруженных моделей faster-whisper: ключ (путь, устройство, compute_type).
_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}


def _whisper_model_class():
    """Ленивый импорт faster_whisper (тяжёлый; нужен только для распознавания)."""
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # ImportError или несовместимая сборка
        raise RuntimeError(
            "Распознавание речи недоступно: не установлен faster-whisper. "
            "Установите его командой pip install faster-whisper."
        ) from exc
    return WhisperModel


def _get_model() -> Any:
    """Загрузить модель из paths.find_whisper_model() (CPU, int8) и закэшировать."""
    model_dir = paths.find_whisper_model()
    key = (str(Path(model_dir).resolve()), "cpu", "int8")
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            model_class = _whisper_model_class()
            try:
                model = model_class(str(model_dir), device="cpu", compute_type="int8", local_files_only=True)
            except Exception as exc:
                raise RuntimeError(f"Не удалось загрузить модель распознавания речи: {exc}") from exc
            _MODEL_CACHE[key] = model
    return model


def clear_model_cache() -> None:
    """Выгрузить закэшированные модели распознавания (освобождает память)."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def _extract_audio(clip: AudioClip, target: Path) -> None:
    """Вырезать ffmpeg'ом интервал in_point..out_point в WAV 16 кГц, моно."""
    source = Path(str(clip.path))
    if not str(clip.path).strip() or not source.is_file():
        raise FileNotFoundError(f"Не найден файл озвучки: {clip.path}")
    start = max(0.0, float(clip.in_point))
    duration = max(0.0, float(clip.out_point) - start)
    if duration <= 0.0:
        raise ValueError("Пустой интервал аудио для распознавания.")
    ffmpeg = paths.find_tool("ffmpeg")
    cmd = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if start > 0.0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += [
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-f", "wav",
        str(target),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
    except OSError as exc:
        raise RuntimeError(f"Не удалось запустить ffmpeg для извлечения аудио: {exc}") from exc
    if proc.returncode != 0 or not target.exists() or target.stat().st_size <= 44:
        lines = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
        tail = lines[-1] if lines else f"код выхода {proc.returncode}"
        raise RuntimeError(f"Не удалось извлечь аудио из «{clip.title or source.name}»: {tail}")


def _read_wav_float32(path: Path):
    """Прочитать 16 кГц/моно/16 бит WAV в одномерный float32 [-1, 1]."""
    try:
        import numpy as np
    except Exception as exc:
        raise RuntimeError("Для распознавания речи не установлен numpy.") from exc
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        width = wav_file.getsampwidth()
        rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())
    if rate != 16000 or channels != 1 or width != 2:
        raise RuntimeError("Ожидался WAV 16 кГц, моно, 16 бит (получен неожиданный формат ffmpeg).")
    if not frames:
        return np.zeros(0, dtype="float32")
    pcm = np.frombuffer(frames, dtype="<i2").astype("float32")
    return pcm / 32768.0


def _report(progress: Callable[[float], Any] | None, value: float) -> None:
    if progress is not None:
        progress(float(max(0.0, min(1.0, value))))


def transcribe_clip(
    clip: AudioClip,
    progress: Callable[[float], Any] | None = None,
    language: str | None = None,
) -> list[Caption]:
    """Распознать речь из аудиоклипа и вернуть субтитры в координатах исходника.

    ``progress`` (если задан) вызывается с дробью 0..1 по мере распознавания.
    ``language`` — код языка («ru», «en»); None/пустая строка — автоопределение.
    Таймкоды результата отсчитываются от начала исходного файла: из звука
    распознаётся только интервал in_point..out_point, а к временам слов
    прибавляется in_point. Фразы группируются make_captions() с параметрами
    по умолчанию (4 слова / 24 символа / 2.8 с).
    """
    if clip is None:
        raise ValueError("Не передан аудиоклип для распознавания.")
    in_point = max(0.0, float(clip.in_point))
    out_point = float(clip.out_point)
    duration = out_point - in_point
    if duration <= 0.01:
        return []

    _report(progress, 0.0)
    with tempfile.TemporaryDirectory(prefix="vertcut-asr-") as tmp_name:
        wav_path = Path(tmp_name) / "audio-16k.wav"
        _extract_audio(clip, wav_path)
        audio = _read_wav_float32(wav_path)
    _report(progress, 0.05)
    if audio.size == 0:
        _report(progress, 1.0)
        return []

    # Длительность именно извлечённого фрагмента — по ней считаем прогресс.
    total = max(0.1, float(audio.size) / 16000.0)
    model = _get_model()
    _report(progress, 0.10)

    lang = str(language).strip() if language else None
    collected: list[CaptionWord] = []
    try:
        with _TRANSCRIBE_LOCK:
            # ВАЖНО: передаём numpy-массив, а не путь. faster-whisper 1.2.1
            # вызывает av.open(..., metadata_errors=...) для декодирования
            # файла, а PyAV 19 этот аргумент уже не принимает. Массив float32
            # 16 кГц обходит декодер и работает на всех сборках.
            segments, _info = model.transcribe(
                audio,
                language=lang or None,
                task="transcribe",
                beam_size=5,
                word_timestamps=True,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            for segment in segments:
                for word in (getattr(segment, "words", None) or ()):
                    text = str(getattr(word, "word", None) or getattr(word, "text", "") or "").strip()
                    if not text:
                        continue
                    try:
                        w_start = in_point + float(word.start)
                        w_end = in_point + float(word.end)
                    except (TypeError, ValueError, AttributeError):
                        continue
                    if not (math.isfinite(w_start) and math.isfinite(w_end)):
                        continue
                    w_start = min(max(w_start, in_point), out_point)
                    w_end = min(max(w_end, w_start), out_point)
                    collected.append(CaptionWord(start=w_start, end=w_end, text=text))
                segment_end = getattr(segment, "end", None)
                if segment_end is not None:
                    _report(progress, 0.10 + 0.85 * min(1.0, max(0.0, float(segment_end) / total)))
    except Exception as exc:
        raise RuntimeError(f"Не удалось распознать речь: {exc}") from exc

    _report(progress, 0.97)
    captions = make_captions(collected)
    # Нулевая длительность слова могла быть продлена на MIN_WORD_DURATION —
    # не выпускаем субтитры за пределы распознанного интервала.
    for caption in captions:
        caption.start = max(in_point, min(caption.start, out_point))
        caption.end = max(caption.start, min(caption.end, out_point))
        for word in caption.words:
            word.start = max(in_point, min(word.start, out_point))
            word.end = min(out_point, max(word.end, word.start))
    _report(progress, 1.0)
    return captions


# ------------------------- генерация ASS -------------------------


def _to_centiseconds(seconds: float) -> int:
    """Секунды -> сотые доли, округление half-up (таймкоды ASS — 2 знака)."""
    value = max(0.0, float(seconds))
    return int(math.floor(value * 100.0 + 0.5 + 1e-9))


def _format_ass_time_cs(centiseconds: int) -> str:
    """Сотые доли секунды -> H:MM:SS.cc (формат таймкодов ASS)."""
    total = max(0, int(centiseconds))
    hours, rest = divmod(total, 360000)
    minutes, rest = divmod(rest, 6000)
    seconds, cs = divmod(rest, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    """Экранировать текст для ASS-диалога.

    libass понимает \\\\ (обратная косая черта), \\{ и \\} (фигурные скобки);
    без этого слова с «{...}» стали бы блоками тегов, а «\\N» — переносом строки.
    """
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _ass_header(style: SubtitleStyle) -> list[str]:
    """Секции [Script Info], [V4+ Styles], [Events] с заголовком таблицы."""
    text_bgr = _ass_bgr(style.text_color, (255, 255, 255))
    highlight_bgr = _ass_bgr(style.highlight_color, (255, 227, 77))
    outline_bgr = _ass_bgr(style.outline_color, (0, 0, 0))
    return [
        "[Script Info]",
        "; VertCut — субтитры 1080x1920",
        "Title: VertCut",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: {CAPTION_STYLE_NAME},{FONT_NAME},{_fmt_number(ass_font_size(style.font_size))},"
            f"&H00{text_bgr},&H00{highlight_bgr},&H00{outline_bgr},&H80{outline_bgr},"
            f"-1,0,0,0,100,100,0,0,1,{_fmt_number(style.outline_width)},{_fmt_number(style.shadow)},"
            "5,30,30,30,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]


def _resolve_phrase(
    text: str, raw_words: Sequence[dict[str, Any]] | None
) -> tuple[list[str], list[tuple[int, int]], list[tuple[float, float]]]:
    """Токены фразы, диапазоны токенов для каждого слова и времена слов.

    Если число слов в ``text`` не совпадает с числом слов из ``words``
    (например, клип обрезан посреди фразы), текст строится из видимых слов,
    чтобы подсветка активного слова не разъезжалась.
    """
    words: list[tuple[float, float]] = []
    word_tokens: list[str] = []
    ranges: list[tuple[int, int]] = []
    for raw in raw_words or ():
        if not isinstance(raw, dict):
            continue
        wtext = str(raw.get("text", raw.get("word", "")) or "").strip()
        if not wtext:
            continue
        try:
            w_start = float(raw.get("start", 0.0))
            w_end = float(raw.get("end", w_start))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(w_start) and math.isfinite(w_end)):
            continue
        parts = wtext.split()
        start_index = len(word_tokens)
        word_tokens.extend(parts)
        ranges.append((start_index, len(word_tokens)))
        words.append((w_start, max(w_start, w_end)))

    phrase_tokens = str(text or "").split()
    if word_tokens and len(phrase_tokens) == len(word_tokens):
        tokens = phrase_tokens
    elif word_tokens:
        tokens = word_tokens
    else:
        tokens = phrase_tokens
        words = []
        ranges = []
    return tokens, ranges, words


def _highlight_states(
    start: float,
    end: float,
    words: Sequence[tuple[float, float]],
    ranges: Sequence[tuple[int, int]],
) -> list[tuple[float, float, tuple[int, ...]]]:
    """Отрезки времени фразы: (начало, конец, индексы жёлтых токенов).

    Пока идёт слово — оно жёлтое; в паузах между словами и до/после них фраза
    видна вся, но без подсветки (так же считает Project.active_caption).
    """
    if end <= start:
        return []
    if not words:
        return [(start, end, ())]
    states: list[tuple[float, float, tuple[int, ...]]] = []
    cursor = start
    for index, (w_start, w_end) in enumerate(words):
        w_start = min(max(w_start, start), end)
        w_end = min(max(w_end, start), end)
        if w_end <= w_start:
            continue
        if w_start > cursor + 1e-9:
            states.append((cursor, w_start, ()))
            cursor = w_start
        if w_end <= cursor + 1e-9:
            continue
        if index < len(ranges):
            lo, hi = ranges[index]
            token_range = tuple(range(lo, hi))
        else:
            token_range = ()
        states.append((cursor, w_end, token_range))
        cursor = w_end
    if cursor < end - 1e-9:
        states.append((cursor, end, ()))

    merged: list[list[Any]] = []
    for s, e, highlight in states:
        if e - s <= 1e-9:
            continue
        if merged and merged[-1][2] == highlight and abs(merged[-1][1] - s) <= 1e-9:
            merged[-1][1] = e
        else:
            merged.append([s, e, highlight])
    return [(float(s), float(e), highlight) for s, e, highlight in merged]


def _compose_caption_text(
    tokens: Sequence[str],
    lines: Sequence[Sequence[int]],
    highlight: Iterable[int],
    text_bgr: str,
    highlight_bgr: str,
) -> str:
    """Текст события: вся фраза построчно, активные токены — highlight_color."""
    highlight_set = set(highlight)
    parts: list[str] = []
    for line_index, line in enumerate(lines):
        if line_index:
            parts.append("\\N")
        for position, token_index in enumerate(line):
            if position:
                parts.append(" ")
            token = _escape_ass_text(tokens[token_index])
            if token_index in highlight_set:
                parts.append(f"{{\\c&H{highlight_bgr}&}}{token}{{\\c&H{text_bgr}&}}")
            else:
                parts.append(token)
    return "".join(parts)


def _events_for_item(item: dict[str, Any], style: SubtitleStyle) -> list[str]:
    """Строки Dialogue для одного субтитра с таймлайна (по событию на слово)."""
    try:
        start = float(item.get("start", 0.0))
        end = float(item.get("end", 0.0))
    except (TypeError, ValueError):
        return []
    if not (math.isfinite(start) and math.isfinite(end)):
        return []
    start = max(0.0, start)
    end = max(start, end)
    if _to_centiseconds(end) <= _to_centiseconds(start):
        return []

    tokens, ranges, words = _resolve_phrase(str(item.get("text") or ""), item.get("words") or [])
    if not tokens:
        return []
    if bool(getattr(style, "uppercase", True)):
        tokens = [token.upper() for token in tokens]
    lines = wrap_caption_tokens(tokens, style)
    if not lines:
        return []

    x = _fmt_number(float(style.position_x) * ASS_WIDTH)
    y = _fmt_number(float(style.position_y) * ASS_HEIGHT)
    position_block = f"{{\\an5\\pos({x},{y})}}"
    text_bgr = _ass_bgr(style.text_color, (255, 255, 255))
    highlight_bgr = _ass_bgr(style.highlight_color, (255, 227, 77))

    # Переводим состояния в сотые доли и склеиваем соседние одинаковые:
    # слово короче 10 мс после округления исчезает, и белые промежутки
    # по обе стороны от него становятся одним событием.
    projected: list[tuple[int, int, tuple[int, ...]]] = []
    for state_start, state_end, highlight in _highlight_states(start, end, words, ranges):
        start_cs = _to_centiseconds(state_start)
        end_cs = _to_centiseconds(state_end)
        if end_cs <= start_cs:
            continue
        if projected and projected[-1][1] == start_cs and projected[-1][2] == highlight:
            projected[-1] = (projected[-1][0], end_cs, highlight)
        else:
            projected.append((start_cs, end_cs, highlight))

    events: list[str] = []
    for start_cs, end_cs, highlight in projected:
        body = _compose_caption_text(tokens, lines, highlight, text_bgr, highlight_bgr)
        events.append(
            f"Dialogue: 0,{_format_ass_time_cs(start_cs)},{_format_ass_time_cs(end_cs)},"
            f"{CAPTION_STYLE_NAME},,0,0,0,,{position_block}{body}"
        )
    return events


def build_ass_text(project: Project) -> str:
    """Собрать ASS-файл (1080x1920) для всех активных субтитров проекта.

    Берёт ``project.timeline_captions()`` (уже учитывает глобальное включение
    субтитров, captions_enabled клипов, тип «голос» и границы in/out).
    На каждое слово фразы создаётся событие: вся фраза видна целиком, активное
    слово выделено ``style.highlight_color``. Если субтитров нет — возвращается
    корректный ASS с пустой секцией [Events].
    """
    style = getattr(project, "subtitle_style", None) or SubtitleStyle()
    lines = _ass_header(style)
    if bool(getattr(project, "subtitles_enabled", True)):
        for item in project.timeline_captions():
            lines.extend(_events_for_item(item, style))
    return "\n".join(lines) + "\n"


__all__ = [
    "ASS_HEIGHT",
    "ASS_WIDTH",
    "CAPTION_PAUSE",
    "CAPTION_STYLE_NAME",
    "FONT_FILE_NAME",
    "FONT_NAME",
    "MAX_LINE_WIDTH",
    "MIN_WORD_DURATION",
    "ass_font_size",
    "build_ass_text",
    "clear_model_cache",
    "font_path",
    "make_captions",
    "transcribe_clip",
    "wrap_caption_lines",
    "wrap_caption_tokens",
]
