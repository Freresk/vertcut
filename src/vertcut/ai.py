"""ИИ-подбор лучших моментов для вертикальной нарезки через DeepSeek API.

Модуль не зависит от Qt: его можно использовать и из GUI, и из тестов.
Сетевой вызов делает только :class:`DeepSeekClient`; локальная равномерная
нарезка (:func:`even_cuts`) и подготовка расшифровки работают без сети.

Пример::

    segments = build_transcript_for_ai(audio_clip.captions, clip.in_point, clip.out_point)
    moments = choose_moments(
        segments, clip.in_point, clip.out_point,
        target_duration=30, max_clips=3, api_key=key,
    )
    # moments == [{"start": 12.5, "end": 41.0, "reason": "..."}, ...]
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
from collections.abc import Mapping
from typing import Any

import requests

from .version import APP_VERSION

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_TIMEOUT = 60.0
API_KEY_ENV = "DEEPSEEK_API_KEY"

MIN_CLIP_SECONDS = 3.0
TARGET_TOLERANCE = 0.35
DEFAULT_REASON = "Лучший момент по выбору DeepSeek"
EVEN_CUT_REASON = "Равномерная нарезка"
MAX_REASON_LENGTH = 300
MAX_TRANSCRIPT_CHARS = 60_000
_MISSING = object()
_EPS = 1e-6

__all__ = [
    "AICutError",
    "DeepSeekClient",
    "choose_moments",
    "even_cuts",
    "build_transcript_for_ai",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "DEEPSEEK_TIMEOUT",
    "MIN_CLIP_SECONDS",
]


class AICutError(RuntimeError):
    """Понятная пользователю ошибка ИИ-нарезки (ключ, сеть, ответ модели)."""


class _BadAIResponse(ValueError):
    """Внутренняя ошибка: ответ модели не удалось разобрать."""


# ---------------------------------------------------------------------------
# DeepSeek API
# ---------------------------------------------------------------------------


def _normalize_messages(messages: Any) -> list[dict[str, str]]:
    """Принять строку, одно сообщение или список сообщений OpenAI-формата."""
    if isinstance(messages, str):
        if not messages.strip():
            raise AICutError("Пустой запрос к DeepSeek API.")
        return [{"role": "user", "content": messages}]
    if isinstance(messages, Mapping):
        messages = [messages]
    if not isinstance(messages, (list, tuple)) or not messages:
        raise AICutError("Пустой запрос к DeepSeek API.")
    normalized: list[dict[str, str]] = []
    for item in messages:
        if isinstance(item, str):
            normalized.append({"role": "user", "content": item})
        elif isinstance(item, Mapping):
            content = item.get("content", "")
            if not isinstance(content, str):
                content = "" if content is None else str(content)
            normalized.append({"role": str(item.get("role") or "user"), "content": content})
        else:
            raise AICutError("Некорректный формат сообщения для DeepSeek API.")
    if not normalized:
        raise AICutError("Пустой запрос к DeepSeek API.")
    return normalized


def _response_json(response: Any) -> Any:
    try:
        data = response.json()
    except Exception:
        text = getattr(response, "text", "") or ""
        if not text.strip():
            raise AICutError("DeepSeek API вернул пустой ответ.") from None
        try:
            data = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise AICutError("DeepSeek API вернул ответ не в формате JSON.") from exc
    return data


def _completion_content(data: Any) -> str:
    """Достать текст ответа ассистента из OpenAI-совместимого JSON."""
    if not isinstance(data, Mapping):
        raise _BadAIResponse("ответ не является JSON-объектом")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise _BadAIResponse("в ответе нет вариантов (choices)")
    first = choices[0]
    message = first.get("message") if isinstance(first, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        content = "".join(parts)
    if content is None:
        content = ""
    text = str(content).strip()
    if not text:
        raise _BadAIResponse("пустой ответ")
    return text


def _api_error_detail(response: Any) -> str:
    """Короткое описание ошибки от API (без ключа и заголовков)."""
    try:
        data = response.json()
    except Exception:
        data = None
    if isinstance(data, Mapping):
        error = data.get("error")
        if isinstance(error, Mapping):
            detail = error.get("message") or error.get("code") or ""
            if detail:
                return str(detail).strip()
        elif error:
            return str(error).strip()
        for key in ("message", "detail"):
            if data.get(key):
                return str(data[key]).strip()
    text = getattr(response, "text", "") or ""
    return " ".join(str(text).split())[:300]


def _deepseek_http_error(status: int, detail: str) -> str:
    detail = " ".join((detail or "").split())
    short = detail[:300]
    if status == 401:
        message = "Неверный API-ключ DeepSeek. Проверьте ключ в настройках VertCut."
    elif status == 402:
        message = "Недостаточно средств на балансе DeepSeek API. Пополните баланс и повторите."
    elif status == 429:
        message = "DeepSeek API ограничил частоту запросов. Повторите попытку через минуту."
    elif status == 400:
        return "DeepSeek API отклонил запрос: " + (short or "некорректный запрос.")
    elif status == 404:
        message = "DeepSeek API: запрошенный ресурс или модель не найдены."
    elif 500 <= status < 600:
        return f"Сервер DeepSeek API временно недоступен (код {status}). Повторите попытку позже."
    else:
        message = f"DeepSeek API вернул ошибку {status}."
    if short and status != 401:
        message += f" ({short})"
    return message


class DeepSeekClient:
    """Минимальный клиент OpenAI-совместимого DeepSeek Chat API.

    Ключ хранится только в памяти; если ``api_key`` не передан, берётся из
    переменной окружения ``DEEPSEEK_API_KEY``. Ключ в коде не прописан.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEEPSEEK_BASE_URL,
        model: str = DEEPSEEK_MODEL,
        timeout: float = DEEPSEEK_TIMEOUT,
    ) -> None:
        if api_key is None:
            api_key = os.environ.get(API_KEY_ENV, "")
        self.api_key = str(api_key or "").strip()
        self.base_url = str(base_url or DEEPSEEK_BASE_URL).strip().rstrip("/")
        self.model = str(model or DEEPSEEK_MODEL).strip()
        self.timeout = timeout

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: Any,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = 2048,
        json_mode: bool = False,
        timeout: float | None = None,
    ) -> str:
        """Отправить сообщения в ``/chat/completions`` и вернуть текст ответа.

        ``messages`` — строка (одно сообщение пользователя), словарь или список
        сообщений формата OpenAI. При любой проблеме выбрасывается
        :class:`AICutError` с понятным русским сообщением.
        """
        if not self.api_key:
            raise AICutError(
                "Не указан API-ключ DeepSeek. Добавьте ключ в настройках VertCut "
                f"или задайте переменную окружения {API_KEY_ENV}."
            )
        if not self.base_url:
            raise AICutError("Не указан адрес API DeepSeek.")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _normalize_messages(messages),
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"VertCut/{APP_VERSION}",
        }
        try:
            response = requests.post(
                self.chat_url,
                headers=headers,
                json=payload,
                timeout=self.timeout if timeout is None else timeout,
            )
        except requests.exceptions.Timeout as exc:
            raise AICutError(
                "DeepSeek API не ответил вовремя. Проверьте подключение к интернету "
                "или повторите попытку позже."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise AICutError(
                "Не удалось подключиться к DeepSeek API. Проверьте подключение "
                "к интернету и повторите попытку."
            ) from exc

        try:
            status = int(getattr(response, "status_code", 200) or 200)
        except (TypeError, ValueError):
            status = 200
        if status != 200:
            raise AICutError(_deepseek_http_error(status, _api_error_detail(response)))

        data = _response_json(response)
        try:
            return _completion_content(data)
        except _BadAIResponse as exc:
            if "пуст" in str(exc):
                raise AICutError("DeepSeek API вернул пустой ответ. Попробуйте повторить запрос.") from exc
            raise AICutError(f"DeepSeek API вернул некорректный ответ: {exc}.") from exc


# ---------------------------------------------------------------------------
# Разбор ответа модели
# ---------------------------------------------------------------------------

_CLIP_LIST_KEYS = (
    "clips",
    "moments",
    "cuts",
    "ranges",
    "results",
    "result",
    "best_moments",
    "best_clips",
    "items",
    "segments",
    "data",
)
_START_KEYS = (
    "start",
    "start_time",
    "startTime",
    "start_sec",
    "start_seconds",
    "from",
    "begin",
    "in_point",
    "in",
    "t_start",
)
_END_KEYS = (
    "end",
    "end_time",
    "endTime",
    "end_sec",
    "end_seconds",
    "to",
    "finish",
    "out_point",
    "out",
    "t_end",
)
_REASON_KEYS = ("reason", "comment", "explanation", "why", "title", "description", "note", "text")
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _looks_like_clip(value: Any) -> bool:
    return isinstance(value, Mapping) and any(k in value for k in _START_KEYS) and any(
        k in value for k in _END_KEYS
    )


def _looks_like_clip_container(value: Any) -> bool:
    if isinstance(value, Mapping):
        if "choices" in value or _looks_like_clip(value):
            return True
        return any(key in value for key in _CLIP_LIST_KEYS)
    if isinstance(value, (list, tuple)):
        return any(isinstance(item, Mapping) for item in value)
    return False


def _loads_lenient(text: str) -> Any:
    """json.loads + терпимость к висячим запятым и python-словарям."""
    cleaned = text.strip().lstrip("\ufeff").strip()
    if not cleaned:
        return _MISSING
    try:
        return json.loads(cleaned)
    except (ValueError, TypeError):
        pass
    repaired = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    if repaired != cleaned:
        try:
            return json.loads(repaired)
        except (ValueError, TypeError):
            pass
    if len(cleaned) <= 400_000:
        try:
            value = ast.literal_eval(cleaned)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return _MISSING
        if isinstance(value, (dict, list)):
            return value
    return _MISSING


def _extract_json(text: str) -> Any:
    """Достать JSON из чистого ответа, ```json-блока или текста с пояснениями."""
    source = (text or "").strip().lstrip("\ufeff").strip()
    if not source:
        raise _BadAIResponse("пустой ответ")
    candidates: list[str] = []
    fence_re = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\r?\n?(.*?)```", re.DOTALL)
    for match in fence_re.finditer(source):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    candidates.append(source)

    fallback: Any = _MISSING
    decoder = json.JSONDecoder()
    for candidate in candidates:
        value = _loads_lenient(candidate)
        if value is not _MISSING:
            if _looks_like_clip_container(value):
                return value
            if fallback is _MISSING:
                fallback = value
            continue
        # В ответе могут быть слова до/после JSON: ищем с первой скобки.
        for index, char in enumerate(candidate):
            if char not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(candidate, index)
            except (ValueError, TypeError):
                continue
            if _looks_like_clip_container(value):
                return value
            if fallback is _MISSING:
                fallback = value
    if fallback is not _MISSING:
        return fallback
    raise _BadAIResponse("ответ не является корректным JSON")


def _response_to_json(reply: Any) -> Any:
    """Привести ответ клиента (строка/словарь/объект) к JSON-значению."""
    if reply is None:
        raise _BadAIResponse("пустой ответ")
    if isinstance(reply, str):
        value = _extract_json(reply)
        if isinstance(value, str):
            value = _extract_json(value)
        return value
    if isinstance(reply, Mapping):
        if "choices" in reply:
            return _extract_json(_completion_content(reply))
        for key in ("content", "text", "output", "response"):
            value = reply.get(key)
            if isinstance(value, str) and value.strip():
                return _extract_json(value)
        return reply
    if isinstance(reply, (list, tuple)):
        return list(reply)
    content = getattr(reply, "content", None)
    if isinstance(content, str):
        value = _extract_json(content)
        if isinstance(value, str):
            value = _extract_json(value)
        return value
    raise _BadAIResponse("неподдерживаемый формат ответа")


def _find_clip_items(data: Any, depth: int = 0) -> list[Any]:
    """Найти список моментов в ответе: список, {"clips": [...]} и т.п."""
    if depth > 5:
        raise _BadAIResponse("слишком глубокая вложенность JSON")
    if isinstance(data, list):
        return list(data)
    if isinstance(data, Mapping):
        # Сначала ищем именно список моментов: в ответе могут быть и общие
        # поля start/end (например, границы всего фрагмента) вместе с clips.
        for key in _CLIP_LIST_KEYS:
            if key not in data:
                continue
            value = data[key]
            if isinstance(value, list):
                return list(value)
            if isinstance(value, Mapping):
                try:
                    return _find_clip_items(value, depth + 1)
                except _BadAIResponse:
                    continue
            if isinstance(value, str) and value.strip():
                try:
                    return _find_clip_items(_extract_json(value), depth + 1)
                except _BadAIResponse:
                    continue
        if _looks_like_clip(data):
            return [data]
        mappings = [v for v in data.values() if _looks_like_clip(v)]
        if mappings:
            return mappings
    raise _BadAIResponse('в ответе нет списка моментов (ожидался ключ "clips")')


def _first_value(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _to_seconds(value: Any) -> float | None:
    """Преобразовать число/строку ("30", "30.5 с", "00:30", "1:02:03") в секунды."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if not isinstance(value, str):
        return None
    text = (
        value.replace("\u00a0", " ")
        .replace("−", "-")
        .replace("–", "-")
        .replace(",", ".")
        .strip()
    )
    if not text:
        return None
    if ":" in text:
        text = re.sub(
            r"\s*(?:сек(?:унд[аы]?)?|s|sec(?:onds?)?)\.?$", "", text, flags=re.IGNORECASE
        ).strip()
        parts = [part.strip() for part in text.split(":")]
        if not 2 <= len(parts) <= 3:
            return None
        try:
            numbers = [float(part) for part in parts]
        except ValueError:
            return None
        if any(not math.isfinite(n) or n < 0 for n in numbers):
            return None
        if any(n >= 60 for n in numbers[1:]):
            return None
        total = 0.0
        for number in numbers:
            total = total * 60.0 + number
        return total
    text = re.sub(
        r"^\s*(?:примерно|около|≈|~)\s*", "", text, flags=re.IGNORECASE
    )
    text = re.sub(
        r"\s*(?:сек(?:унд[аы]?)?|s|sec(?:onds?)?|с)\.?$", "", text, flags=re.IGNORECASE
    )
    text = text.replace(" ", "")
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _clean_reason(value: Any) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    if len(text) > MAX_REASON_LENGTH:
        text = text[: MAX_REASON_LENGTH - 1].rstrip() + "…"
    return text


def _candidate_from_item(item: Any) -> tuple[float, float, str] | None:
    if isinstance(item, Mapping):
        start = _first_value(item, _START_KEYS)
        end = _first_value(item, _END_KEYS)
        reason = _first_value(item, _REASON_KEYS)
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        start, end = item[0], item[1]
        reason = item[2] if len(item) > 2 else ""
    else:
        return None
    start_f = _to_seconds(start)
    end_f = _to_seconds(end)
    if start_f is None or end_f is None:
        return None
    if end_f < start_f:
        start_f, end_f = end_f, start_f
    return start_f, end_f, _clean_reason(reason) or DEFAULT_REASON


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _normalize_clips(
    candidates: list[tuple[float, float, str]],
    clip_start: float,
    clip_end: float,
    target_duration: float,
    max_clips: int,
) -> list[dict[str, Any]]:
    """Проверить и подровнять моменты под ограничения.

    * каждый диапазон обрезается по [clip_start; clip_end];
    * длительность приводится к target ±35% (но не меньше 3 с, если длина
      исходного фрагмента это позволяет); слишком длинный момент укорачивается
      вокруг середины, слишком короткий — расширяется вокруг середины;
    * пересекающиеся моменты отбрасываются: приоритет у более раннего в ответе
      модели (модель просят перечислить лучшие первыми);
    * результат отсортирован по времени начала.
    """
    available = clip_end - clip_start
    target = max(float(target_duration), MIN_CLIP_SECONDS)
    min_duration = max(MIN_CLIP_SECONDS, target * (1.0 - TARGET_TOLERANCE))
    max_duration = max(MIN_CLIP_SECONDS, target * (1.0 + TARGET_TOLERANCE))
    min_duration = min(min_duration, available)
    max_duration = min(max_duration, available)
    if max_duration < min_duration:
        max_duration = min_duration = available

    accepted: list[dict[str, Any]] = []
    for start, end, reason in candidates:
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        if end < start:
            start, end = end, start
        start = _clamp(start, clip_start, clip_end)
        end = _clamp(end, clip_start, clip_end)
        if end - start <= _EPS:
            continue
        if end - start < min_duration:
            center = (start + end) / 2.0
            start = center - min_duration / 2.0
            end = center + min_duration / 2.0
            if start < clip_start:
                end += clip_start - start
                start = clip_start
            if end > clip_end:
                start -= end - clip_end
                end = clip_end
            start = max(start, clip_start)
        elif end - start > max_duration:
            center = (start + end) / 2.0
            start = center - max_duration / 2.0
            end = center + max_duration / 2.0
            if start < clip_start:
                end += clip_start - start
                start = clip_start
            if end > clip_end:
                start -= end - clip_end
                end = clip_end
            start = max(start, clip_start)
        start_out = _clamp(round(start, 3), clip_start, clip_end)
        end_out = _clamp(round(end, 3), clip_start, clip_end)
        duration = end_out - start_out
        if duration <= _EPS:
            continue
        if available >= MIN_CLIP_SECONDS - 1e-9 and duration < MIN_CLIP_SECONDS - 0.002:
            continue
        if duration < min_duration - 0.002 or duration > max_duration + 0.002:
            continue
        if any(
            start_out < other["end"] - _EPS and end_out > other["start"] + _EPS
            for other in accepted
        ):
            continue
        accepted.append({"start": start_out, "end": end_out, "reason": reason})
        if len(accepted) >= max_clips:
            break
    accepted.sort(key=lambda item: (item["start"], item["end"]))
    return accepted


# ---------------------------------------------------------------------------
# Подготовка расшифровки и локальная нарезка
# ---------------------------------------------------------------------------


def build_transcript_for_ai(captions: Any, in_point: float, out_point: float) -> list[dict[str, Any]]:
    """Отобрать субтитры, попадающие в [in_point; out_point], для промпта ИИ.

    Возвращает список ``{"start": float, "end": float, "text": str}`` в тех же
    координатах, что и исходные субтитры (обычно — секунды от начала файла).
    Субтитры на границах обрезаются по in_point/out_point, пустые и
    невалидные пропускаются. Исходные объекты не изменяются.
    """
    try:
        low = float(in_point)
        high = float(out_point)
    except (TypeError, ValueError):
        return []
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return []
    if captions is None:
        return []
    if isinstance(captions, Mapping) or (
        hasattr(captions, "start") and hasattr(captions, "end")
    ):
        items = [captions]
    else:
        try:
            items = list(captions)
        except TypeError:
            return []
    result: list[dict[str, Any]] = []
    for caption in items:
        if isinstance(caption, Mapping):
            start_raw = _first_value(caption, ("start", "start_time", "from", "begin"))
            end_raw = _first_value(caption, ("end", "end_time", "to", "finish"))
            text_raw = _first_value(caption, ("text", "content", "caption"))
        else:
            start_raw = getattr(caption, "start", None)
            end_raw = getattr(caption, "end", None)
            text_raw = getattr(caption, "text", None)
        start = _to_seconds(start_raw)
        end = _to_seconds(end_raw)
        if start is None or end is None:
            continue
        if end < start:
            start, end = end, start
        text = " ".join(str(text_raw).split()) if text_raw is not None else ""
        if not text:
            continue
        clipped_start = max(start, low)
        clipped_end = min(end, high)
        if clipped_end - clipped_start <= _EPS:
            continue
        clipped_start = max(low, round(clipped_start, 3))
        clipped_end = min(high, round(clipped_end, 3))
        if clipped_end - clipped_start <= _EPS:
            continue
        result.append({"start": clipped_start, "end": clipped_end, "text": text})
    result.sort(key=lambda item: (item["start"], item["end"]))
    return result


def _prepare_transcript(segments: Any, clip_start: float, clip_end: float) -> list[dict[str, Any]]:
    """Привести segments к списку {start, end, text} внутри выбранного фрагмента."""
    raw = segments
    if isinstance(raw, Mapping):
        unwrapped = None
        for key in ("segments", "captions", "transcript", "items"):
            if isinstance(raw.get(key), (list, tuple)):
                unwrapped = raw[key]
                break
        raw = [raw] if unwrapped is None else unwrapped
    if isinstance(raw, str):
        text = " ".join(raw.split())
        if not text:
            return []
        return [{"start": clip_start, "end": clip_end, "text": text}]
    if raw is None:
        return []
    if not isinstance(raw, (Mapping, list, tuple)) and hasattr(raw, "start") and hasattr(raw, "end"):
        raw = [raw]
    if isinstance(raw, (list, tuple)) and raw and all(isinstance(item, str) for item in raw):
        text = "\n".join(" ".join(item.split()) for item in raw if item.strip())
        if not text.strip():
            return []
        return [{"start": clip_start, "end": clip_end, "text": text}]
    try:
        items = list(raw)
    except TypeError:
        return []
    prepared: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, Mapping):
            start_raw = _first_value(item, ("start", "start_time", "startTime", "from", "begin", "in_point"))
            end_raw = _first_value(item, ("end", "end_time", "endTime", "to", "finish", "out_point"))
            text_raw = _first_value(item, ("text", "content", "caption", "sentence"))
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            start_raw, end_raw, text_raw = item[0], item[1], item[2]
        else:
            start_raw = getattr(item, "start", None)
            end_raw = getattr(item, "end", None)
            text_raw = getattr(item, "text", None)
        start = _to_seconds(start_raw)
        end = _to_seconds(end_raw)
        if start is None or end is None:
            continue
        if end < start:
            start, end = end, start
        text = " ".join(str(text_raw).split()) if text_raw is not None else ""
        if not text:
            continue
        clipped_start = max(start, clip_start)
        clipped_end = min(end, clip_end)
        if clipped_end - clipped_start <= _EPS:
            continue
        prepared.append(
            {"start": round(clipped_start, 3), "end": round(clipped_end, 3), "text": text}
        )
    prepared.sort(key=lambda item: (item["start"], item["end"]))
    return prepared


def even_cuts(
    clip_start: float,
    clip_end: float,
    target_duration: float,
    max_clips: int = 3,
) -> list[dict[str, Any]]:
    """Локально (без сети) равномерно разделить фрагмент на части ~target.

    Интервал делится на максимально равные части; их число примерно равно
    ``длина / target_duration`` и ограничено ``max_clips``. Если длина
    позволяет, каждая часть будет не короче 3 секунд. Возвращает список
    ``{"start", "end", "reason"}``, отсортированный по времени.
    """
    try:
        start = float(clip_start)
        end = float(clip_end)
        target = float(target_duration)
        limit = int(max_clips)
    except (TypeError, ValueError) as exc:
        raise ValueError("Некорректные параметры равномерной нарезки.") from exc
    if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(target)):
        raise ValueError("Некорректные параметры равномерной нарезки.")
    if end <= start:
        raise ValueError("Конец фрагмента должен быть больше начала.")
    if target <= 0:
        raise ValueError("Целевая длительность должна быть больше нуля.")
    if limit <= 0:
        return []

    total = end - start
    effective_target = max(target, MIN_CLIP_SECONDS)
    desired = int(total / effective_target + 0.5)
    # Не делаем клипы короче 3 секунд, если исходный фрагмент длиннее 3 секунд.
    max_by_minimum = max(1, int(total // MIN_CLIP_SECONDS + 1e-9))
    count = max(1, min(limit, max(desired, 1), max_by_minimum))

    boundaries: list[float] = [start]
    for index in range(1, count):
        boundaries.append(round(start + total * index / count, 3))
    boundaries.append(end)

    result: list[dict[str, Any]] = []
    for index in range(count):
        part_start = boundaries[index]
        part_end = boundaries[index + 1]
        if part_end - part_start <= _EPS:
            continue
        result.append({"start": part_start, "end": part_end, "reason": EVEN_CUT_REASON})
    return result


# ---------------------------------------------------------------------------
# Выбор моментов через DeepSeek
# ---------------------------------------------------------------------------


_SYSTEM_PROMPT = (
    "Ты — опытный монтажёр коротких вертикальных видео для Shorts, Reels и TikTok. "
    "Ты выбираешь лучшие смысловые фрагменты для нарезки и отвечаешь только "
    "валидным JSON на русском языке, без Markdown и без пояснений вокруг JSON."
)


def _build_messages(
    transcript: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    target_duration: float,
    max_clips: int,
) -> list[dict[str, str]]:
    available = clip_end - clip_start
    target = max(float(target_duration), MIN_CLIP_SECONDS)
    min_duration = min(available, max(MIN_CLIP_SECONDS, target * (1.0 - TARGET_TOLERANCE)))
    max_duration = min(available, max(MIN_CLIP_SECONDS, target * (1.0 + TARGET_TOLERANCE)))

    lines: list[str] = []
    used = 0
    truncated = False
    for segment in transcript:
        line = f"[{segment['start']:.2f}–{segment['end']:.2f}] {segment['text']}"
        if used + len(line) + 1 > MAX_TRANSCRIPT_CHARS and lines:
            truncated = True
            break
        lines.append(line)
        used += len(line) + 1
    transcript_text = "\n".join(lines)
    if truncated:
        transcript_text += "\n…(расшифровка сокращена из-за длины)"
    if available < target * (1.0 - TARGET_TOLERANCE):
        note = (
            f"Исходный фрагмент короче целевой длительности, поэтому допустимая "
            f"длительность клипа ограничена его длиной: от {min_duration:.2f} до "
            f"{max_duration:.2f} секунд."
        )
    else:
        note = (
            f"Допустимая длительность одного клипа: от {min_duration:.2f} до "
            f"{max_duration:.2f} секунд (не меньше {MIN_CLIP_SECONDS:.0f} секунд)."
        )

    prompt = (
        "Ты — опытный монтажёр коротких вертикальных видео для Shorts, Reels и TikTok. "
        "Выбери из расшифровки речи лучшие моменты для нарезки.\n\n"
        "Параметры нарезки:\n"
        f"- исходный фрагмент видео: с {clip_start:.2f} по {clip_end:.2f} секунд "
        "(время в секундах от начала исходного файла);\n"
        f"- целевая длительность одного клипа: {float(target_duration):.1f} секунд;\n"
        f"- {note}\n"
        f"- не более {max_clips} клипов;\n"
        f"- клипы не должны пересекаться и должны полностью находиться внутри "
        f"[{clip_start:.2f}; {clip_end:.2f}];\n"
        "- выбирай законченные по смыслу фрагменты: сильный крючок в начале, яркая мысль, "
        "польза или эмоция; не начинай и не заканчивай клип посреди слова или незавершённой фразы;\n"
        "- если подходящих моментов меньше максимума, верни только лучшие.\n\n"
        "Расшифровка речи (таймкоды — в секундах от начала исходного файла):\n"
        f"{transcript_text}\n\n"
        "Перечисли выбранные моменты в порядке важности — от лучшего к худшему.\n"
        "Ответь ТОЛЬКО валидным JSON без Markdown и без пояснений, строго такого формата:\n"
        '{"clips": [{"start": 12.5, "end": 42.5, "reason": "кратко, почему этот момент лучший"}]}\n'
        "Поля start и end — числа в секундах в тех же координатах, что и таймкоды расшифровки. "
        "Поле reason — короткое объяснение на русском."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def choose_moments(
    segments: Any,
    clip_start: float,
    clip_end: float,
    target_duration: float = 30.0,
    max_clips: int = 3,
    client: Any | None = None,
    api_key: str | None = None,
    *,
    base_url: str = DEEPSEEK_BASE_URL,
    model: str = DEEPSEEK_MODEL,
    timeout: float = DEEPSEEK_TIMEOUT,
) -> list[dict[str, Any]]:
    """Выбрать лучшие непересекающиеся моменты через DeepSeek.

    ``segments`` — расшифровка из :func:`build_transcript_for_ai` (список
    словарей с start/end/text), объекты Caption или просто текст. Время в
    ``segments`` и в ``clip_start``/``clip_end`` — в одной системе координат
    (обычно секунды от начала исходного файла). Результат — проверенные
    диапазоны ``{"start", "end", "reason"}`` внутри [clip_start; clip_end],
    отсортированные по началу.

    Для сетевого вызова передайте либо ``client`` с методом ``chat(messages)``
    (например, :class:`DeepSeekClient`), либо ``api_key``. Если не передан ни
    тот, ни другой, ключ берётся из переменной окружения ``DEEPSEEK_API_KEY``.
    Все ошибки ключа, сети и ответа модели приходят как :class:`AICutError`.
    """
    try:
        start = float(clip_start)
        end = float(clip_end)
        target = float(target_duration)
        limit = int(max_clips)
    except (TypeError, ValueError) as exc:
        raise ValueError("Некорректные параметры ИИ-нарезки.") from exc
    if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(target)):
        raise ValueError("Некорректные параметры ИИ-нарезки.")
    if end <= start:
        raise ValueError("Конец фрагмента должен быть больше начала.")
    if target <= 0:
        raise ValueError("Целевая длительность должна быть больше нуля.")
    if limit <= 0:
        return []
    available = end - start
    if available < MIN_CLIP_SECONDS - 1e-9:
        raise AICutError(
            "Выбранный фрагмент короче 3 секунд — ИИ не может подобрать моменты "
            "длительностью от 3 секунд."
        )

    # Короткий путь для GUI: allow choose_moments(..., "sk-...") как api_key.
    if isinstance(client, str) and api_key is None:
        api_key, client = client, None

    transcript = _prepare_transcript(segments, start, end)
    if not transcript:
        raise AICutError(
            "Нет текста расшифровки для выбранного фрагмента. Сначала распознайте речь."
        )

    messages = _build_messages(transcript, start, end, target, limit)

    if client is None:
        client = DeepSeekClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
        )
    if not callable(getattr(client, "chat", None)):
        raise AICutError("Клиент DeepSeek должен иметь метод chat(messages).")

    try:
        if isinstance(client, DeepSeekClient):
            # Запас токенов на длинные объяснения и большое число моментов.
            # У deepseek-reasoner JSON-режим может быть недоступен — ему
            # достаточно строгой инструкции в промпте, а разбор всё равно
            # терпим к ```json и тексту вокруг JSON.
            use_json_mode = "reasoner" not in str(getattr(client, "model", "") or "").lower()
            reply = client.chat(
                messages,
                json_mode=use_json_mode,
                max_tokens=max(2048, min(8192, 512 * limit + 256)),
            )
        else:
            reply = client.chat(messages)
    except AICutError:
        raise
    except Exception as exc:  # noqa: BLE001 — любую ошибку клиента показываем понятно
        raise AICutError(f"Не удалось получить ответ от DeepSeek API: {exc}") from exc

    if reply is None or (isinstance(reply, str) and not reply.strip()):
        raise AICutError("DeepSeek вернул пустой ответ. Попробуйте повторить запрос.")

    try:
        payload = _response_to_json(reply)
        raw_clips = _find_clip_items(payload)
    except _BadAIResponse as exc:
        message = str(exc)
        if "пуст" in message:
            raise AICutError("DeepSeek вернул пустой ответ. Попробуйте повторить запрос.") from exc
        raise AICutError(
            "Не удалось разобрать ответ DeepSeek как JSON со списком моментов: "
            f"{message}. Попробуйте повторить запрос."
        ) from exc

    if not raw_clips:
        raise AICutError(
            "DeepSeek не выбрал ни одного момента. Попробуйте изменить длительность "
            "или выбрать другой фрагмент."
        )

    candidates: list[tuple[float, float, str]] = []
    for item in raw_clips:
        candidate = _candidate_from_item(item)
        if candidate is not None:
            candidates.append(candidate)

    clips = _normalize_clips(candidates, start, end, target, limit)
    if not clips:
        raise AICutError(
            "DeepSeek предложил моменты, но ни один не подошёл под ограничения "
            f"(внутри [{start:.2f}; {end:.2f}], длительность около {target:.1f} секунд, "
            "без пересечений). Попробуйте повторить запрос."
        )
    return clips
