"""Тесты ИИ-нарезки VertCut. Все сетевые вызовы подменены monkeypatch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import requests

# Встроенный Python из .python313 использует python313._pth и игнорирует
# PYTHONPATH, поэтому добавляем src сами — тест запускается и без настройки.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vertcut import ai
from vertcut.ai import (
    AICutError,
    DeepSeekClient,
    build_transcript_for_ai,
    choose_moments,
    even_cuts,
)
from vertcut.project import Caption

SEGMENTS = [
    {"start": 0.0, "end": 4.0, "text": "Первая мысль."},
    {"start": 4.5, "end": 9.0, "text": "Вторая мысль."},
    {"start": 9.5, "end": 14.0, "text": "Третья мысль."},
]


# ---------------------------------------------------------------------------
# Вспомогательные объекты
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: object = None, *, text: str | None = None):
        self.status_code = status_code
        self._payload = payload
        if text is not None:
            self.text = text
        elif payload is not None:
            self.text = json.dumps(payload, ensure_ascii=False)
        else:
            self.text = ""

    def json(self):
        if self._payload is None:
            raise ValueError("В ответе нет JSON")
        return self._payload


class FakeClient:
    """Клиент DeepSeek с методом chat(messages) без сети."""

    def __init__(self, reply: object = None, error: BaseException | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[dict] = []

    def chat(self, messages, *args, **kwargs):
        self.calls.append({"messages": messages, "args": args, "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        return self.reply


def completion(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Ни один тест не должен случайно обратиться к настоящему DeepSeek API."""

    def blocked(*args, **kwargs):
        raise AssertionError("Тест попытался выполнить реальный HTTP-запрос")

    monkeypatch.setattr(ai.requests, "post", blocked)
    monkeypatch.setattr(ai.requests, "get", blocked)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


# ---------------------------------------------------------------------------
# DeepSeekClient.chat
# ---------------------------------------------------------------------------


def test_chat_sends_expected_request_and_returns_content(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return FakeResponse(200, completion("Привет!"))

    monkeypatch.setattr(ai.requests, "post", fake_post)
    client = DeepSeekClient(
        api_key="sk-test-key", base_url="https://api.deepseek.com/", timeout=42
    )
    messages = [
        {"role": "system", "content": "Ты помощник."},
        {"role": "user", "content": "Здравствуйте!"},
    ]
    assert client.chat(messages) == "Привет!"
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://api.deepseek.com/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test-key"
    assert call["headers"]["Content-Type"] == "application/json"
    payload = call["json"]
    assert payload["model"] == "deepseek-chat"
    assert payload["messages"] == messages
    assert payload["stream"] is False
    assert payload["temperature"] == pytest.approx(0.2)
    assert payload["max_tokens"] == 2048
    assert "response_format" not in payload
    assert call["timeout"] == 42
    assert "sk-test-key" not in json.dumps(payload)


def test_chat_accepts_plain_string_and_dict_and_custom_options(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return FakeResponse(200, completion("ок"))

    monkeypatch.setattr(ai.requests, "post", fake_post)
    client = DeepSeekClient(
        api_key="k",
        base_url="https://example.test/v1/",
        model="deepseek-reasoner",
        timeout=60,
    )
    assert client.chat("Верни JSON", temperature=0.7, max_tokens=123, json_mode=True, timeout=3) == "ок"
    call = calls[0]
    assert call["url"] == "https://example.test/v1/chat/completions"
    assert call["json"]["model"] == "deepseek-reasoner"
    assert call["json"]["messages"] == [{"role": "user", "content": "Верни JSON"}]
    assert call["json"]["response_format"] == {"type": "json_object"}
    assert call["json"]["temperature"] == pytest.approx(0.7)
    assert call["json"]["max_tokens"] == 123
    assert call["timeout"] == 3

    assert client.chat({"role": "user", "content": "Привет"}) == "ок"
    assert calls[1]["json"]["messages"] == [{"role": "user", "content": "Привет"}]
    assert "response_format" not in calls[1]["json"]


def test_chat_takes_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    captured: dict = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse(200, completion("ок"))

    monkeypatch.setattr(ai.requests, "post", fake_post)
    client = DeepSeekClient()
    assert client.api_key == "env-key"
    assert client.chat("hi") == "ок"
    assert captured["headers"]["Authorization"] == "Bearer env-key"


def test_chat_without_api_key_raises_before_network(monkeypatch):
    called: list = []
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: called.append(1))
    for key in ("", "   ", None):
        client = DeepSeekClient(api_key=key)
        with pytest.raises(AICutError, match="API-ключ"):
            client.chat("Привет")
    assert called == []


def test_chat_rejects_empty_prompt_and_messages(monkeypatch):
    client = DeepSeekClient(api_key="k")
    with pytest.raises(AICutError, match="Пустой запрос"):
        client.chat("   ")
    with pytest.raises(AICutError, match="Пустой запрос"):
        client.chat([])
    with pytest.raises(AICutError, match="Некорректный формат"):
        client.chat([object()])


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (401, {"error": {"message": "Authentication Fails"}}, "Неверный API-ключ"),
        (402, {"error": {"message": "Insufficient Balance"}}, "Недостаточно средств"),
        (429, {"error": {"message": "Rate limit reached"}}, "частоту"),
        (400, {"error": {"message": "Model Not Exist"}}, "отклонил"),
        (404, {"error": {"message": "Not Found"}}, "не найдены"),
        (500, {"error": {"message": "Internal"}}, "недоступен"),
        (503, {"error": {"message": "Overloaded"}}, "503"),
        (418, {"error": {"message": "teapot"}}, "418"),
        (403, {"error": {"message": "Forbidden"}}, "403"),
    ],
)
def test_chat_http_errors_are_russian_aicut_errors(monkeypatch, status, payload, expected):
    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: FakeResponse(status, payload))
    client = DeepSeekClient(api_key="k")
    with pytest.raises(AICutError) as info:
        client.chat("Привет")
    assert expected in str(info.value)
    assert "sk-" not in str(info.value)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (requests.exceptions.Timeout("timed out"), "вовремя"),
        (requests.exceptions.ConnectionError("no network"), "подключиться"),
        (requests.exceptions.SSLError("bad cert"), "подключиться"),
    ],
)
def test_chat_network_errors_become_aicut_errors(monkeypatch, error, expected):
    def fake_post(url, **kwargs):
        raise error

    monkeypatch.setattr(ai.requests, "post", fake_post)
    client = DeepSeekClient(api_key="k")
    with pytest.raises(AICutError, match=expected):
        client.chat("Привет")


def test_chat_errors_on_bad_json_and_empty_content(monkeypatch):
    client = DeepSeekClient(api_key="k")

    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: FakeResponse(200, None, text="не json"))
    with pytest.raises(AICutError, match="не в формате JSON"):
        client.chat("Привет")

    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: FakeResponse(200, {"choices": []}))
    with pytest.raises(AICutError, match="некорректный ответ"):
        client.chat("Привет")

    empty = {"choices": [{"message": {"role": "assistant", "content": "   "}}]}
    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: FakeResponse(200, empty))
    with pytest.raises(AICutError, match="пустой ответ"):
        client.chat("Привет")

    no_content = {"choices": [{"message": {"role": "assistant"}}]}
    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: FakeResponse(200, no_content))
    with pytest.raises(AICutError, match="пустой ответ"):
        client.chat("Привет")


def test_chat_falls_back_to_response_text_if_json_method_fails(monkeypatch):
    payload = completion("Ответ из текста")

    class TextOnlyResponse:
        status_code = 200
        text = json.dumps(payload, ensure_ascii=False)

        def json(self):
            raise ValueError("не умею")

    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: TextOnlyResponse())
    client = DeepSeekClient(api_key="k")
    assert client.chat("Привет") == "Ответ из текста"


def test_chat_accepts_list_content_parts(monkeypatch):
    payload = {"choices": [{"message": {"content": [{"type": "text", "text": "Часть 1. "}, {"text": "Часть 2."}]}}]}
    monkeypatch.setattr(ai.requests, "post", lambda url, **kw: FakeResponse(200, payload))
    assert DeepSeekClient(api_key="k").chat("Привет") == "Часть 1. Часть 2."


# ---------------------------------------------------------------------------
# choose_moments: промпт, форматы ответа, проверка диапазонов
# ---------------------------------------------------------------------------


def test_choose_moments_fenced_json_prompt_is_russian_and_contains_transcript():
    client = FakeClient(
        '```json\n{"clips": ['
        '{"start": 1, "end": 12, "reason": "Яркое начало"}, '
        '{"start": 14, "end": 25, "reason": "Полезный совет"}]}\n```'
    )
    result = choose_moments(SEGMENTS, 0, 30, target_duration=10, max_clips=3, client=client)
    assert result == [
        {"start": 1.0, "end": 12.0, "reason": "Яркое начало"},
        {"start": 14.0, "end": 25.0, "reason": "Полезный совет"},
    ]
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["args"] == () and call["kwargs"] == {}
    messages = call["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    prompt = messages[-1]["content"]
    for needle in (
        "JSON",
        "Первая мысль.",
        "Вторая мысль.",
        "Третья мысль.",
        "start",
        "end",
        "reason",
        "0.00",
        "30.00",
        "10.0",
        "3",
    ):
        assert needle in prompt
    assert "JSON" in messages[0]["content"]
    # Промпт просит русское объяснение и абсолютные секунды.
    assert "на русском" in prompt
    assert "секундах" in prompt


@pytest.mark.parametrize(
    "reply",
    [
        '[{"start": 2, "end": 12, "reason": "a"}]',
        '{"moments": [{"start": 2, "end": 12, "reason": "a"}]}',
        '{"clips": [{"start_time": "00:02", "end_time": "00:12", "comment": "a"}]}',
        'Вот лучший вариант:\n{"clips": [{"start": 2, "end": 12, "reason": "a"}]}\nГотово!',
        "{'clips': [{'start': 2, 'end': 12, 'reason': 'a'}]}",
        '{"clips": [{"start": 2, "end": 12, "reason": "a"},],}',
        '{"clips": [{"start": 2, "end": 12, "reason": "a",}]}',
        '```\n{"clips": [{"start": 2, "end": 12, "reason": "a"}]}\n```',
        '```json\n[{"start": 2, "end": 12, "reason": "a"}]\n```',
        '{"result": {"clips": [{"start": 2, "end": 12, "reason": "a"}]}}',
        '{"start": 0, "end": 30, "clips": [{"start": 2, "end": 12, "reason": "a"}]}',
        '{"clips": [[2, 12, "a"]]}',
        '{"clips": [{"start": 12, "end": 2, "reason": "a"}]}',
    ],
)
def test_choose_moments_parses_multiple_json_formats(reply):
    client = FakeClient(reply)
    result = choose_moments(SEGMENTS, 0, 30, target_duration=10, max_clips=3, client=client)
    assert result == [{"start": 2.0, "end": 12.0, "reason": "a"}]


def test_choose_moments_clamps_sorts_and_drops_overlaps():
    client = FakeClient(
        json.dumps(
            {
                "clips": [
                    {"start": 80, "end": 100, "reason": "конец"},
                    {"start": -5, "end": 15, "reason": "начало"},
                    {"start": 15, "end": 35, "reason": "пересечение"},
                    {"start": 30, "end": 50, "reason": "середина"},
                ]
            },
            ensure_ascii=False,
        )
    )
    segments = [{"start": 10, "end": 100, "text": "Длинный рассказ без пауз."}]
    result = choose_moments(segments, 10, 100, target_duration=20, max_clips=3, client=client)
    assert result == [
        {"start": 10.0, "end": 23.0, "reason": "начало"},
        {"start": 30.0, "end": 50.0, "reason": "середина"},
        {"start": 80.0, "end": 100.0, "reason": "конец"},
    ]
    assert [c["start"] for c in result] == sorted(c["start"] for c in result)
    for clip in result:
        assert 10 <= clip["start"] < clip["end"] <= 100
    for left, right in zip(result, result[1:]):
        assert left["end"] <= right["start"]


def test_choose_moments_respects_max_clips_and_ranking():
    client = FakeClient(
        json.dumps(
            {
                "clips": [
                    {"start": 0, "end": 10, "reason": "лучший"},
                    {"start": 9, "end": 19, "reason": "перекрывает лучший"},
                    {"start": 0, "end": 10, "reason": "дубль"},
                    {"start": 20, "end": 30, "reason": "второй"},
                    {"start": 40, "end": 50, "reason": "третий"},
                    {"start": 60, "end": 70, "reason": "четвёртый лишний"},
                ]
            },
            ensure_ascii=False,
        )
    )
    result = choose_moments(SEGMENTS, 0, 120, target_duration=10, max_clips=3, client=client)
    assert [c["reason"] for c in result] == ["лучший", "второй", "третий"]
    assert len(result) == 3
    for left, right in zip(result, result[1:]):
        assert left["end"] <= right["start"]


def test_choose_moments_adjusts_duration_to_target_tolerance():
    target = 20.0
    client = FakeClient(
        json.dumps(
            {
                "clips": [
                    {"start": 50, "end": 51, "reason": "короткий"},
                    {"start": 60, "end": 110, "reason": "длинный"},
                    {"start": 5, "end": 11, "reason": "шесть секунд"},
                ]
            },
            ensure_ascii=False,
        )
    )
    result = choose_moments(SEGMENTS, 0, 120, target_duration=target, max_clips=3, client=client)
    by_reason = {c["reason"]: c for c in result}
    assert set(by_reason) == {"короткий", "длинный", "шесть секунд"}
    assert by_reason["короткий"] == {"start": 44.0, "end": 57.0, "reason": "короткий"}
    assert by_reason["длинный"] == {"start": 71.5, "end": 98.5, "reason": "длинный"}
    assert by_reason["шесть секунд"] == {"start": 1.5, "end": 14.5, "reason": "шесть секунд"}
    for clip in result:
        duration = clip["end"] - clip["start"]
        assert target * 0.65 - 1e-6 <= duration <= target * 1.35 + 1e-6
        assert duration >= 3.0
    # Результат всё равно отсортирован по времени начала.
    assert [c["start"] for c in result] == [1.5, 44.0, 71.5]


def test_choose_moments_guarantees_min_three_seconds_for_short_target():
    client = FakeClient(
        json.dumps(
            {
                "clips": [
                    {"start": 0, "end": 0.5, "reason": "короткий"},
                    {"start": 17, "end": 20, "reason": "финал"},
                ]
            },
            ensure_ascii=False,
        )
    )
    result = choose_moments(SEGMENTS, 0, 20, target_duration=3, max_clips=2, client=client)
    assert result == [
        {"start": 0.0, "end": 3.0, "reason": "короткий"},
        {"start": 17.0, "end": 20.0, "reason": "финал"},
    ]
    assert all(c["end"] - c["start"] >= 3.0 for c in result)


def test_choose_moments_uses_whole_clip_if_target_is_longer():
    client = FakeClient(
        json.dumps(
            {"clips": [{"start": 0, "end": 4, "reason": "весь фрагмент"}, {"start": 5, "end": 9, "reason": "лишний"}]},
            ensure_ascii=False,
        )
    )
    result = choose_moments(SEGMENTS, 0, 10, target_duration=30, max_clips=3, client=client)
    assert result == [{"start": 0.0, "end": 10.0, "reason": "весь фрагмент"}]


def test_choose_moments_default_reason_and_long_reason_truncation():
    long_reason = "Очень длинное объяснение. " * 30
    client = FakeClient(
        json.dumps(
            {
                "clips": [
                    {"start": 14, "end": 25, "reason": long_reason},
                    {"start": 1, "end": 12},
                ]
            },
            ensure_ascii=False,
        )
    )
    result = choose_moments(SEGMENTS, 0, 30, target_duration=10, max_clips=3, client=client)
    assert result[0]["reason"] == ai.DEFAULT_REASON
    assert result[1]["reason"].endswith("…")
    assert len(result[1]["reason"]) <= ai.MAX_REASON_LENGTH
    assert result[1]["reason"].startswith("Очень длинное объяснение.")


def test_choose_moments_accepts_caption_objects_and_plain_text():
    reply = json.dumps({"clips": [{"start": 2, "end": 12, "reason": "ок"}]}, ensure_ascii=False)
    captions = [
        Caption(start=1.0, end=4.0, text="Привет из субтитров"),
        {"start": 5.0, "end": 9.0, "text": "Второй субтитр"},
    ]
    client = FakeClient(reply)
    result = choose_moments(captions, 0, 20, target_duration=10, max_clips=3, client=client)
    assert result == [{"start": 2.0, "end": 12.0, "reason": "ок"}]
    prompt = client.calls[0]["messages"][-1]["content"]
    assert "Привет из субтитров" in prompt
    assert "Второй субтитр" in prompt

    client2 = FakeClient(reply)
    result2 = choose_moments("Просто текст расшифровки без таймкодов.", 0, 20, target_duration=10, client=client2)
    assert result2 == [{"start": 2.0, "end": 12.0, "reason": "ок"}]
    assert "Просто текст расшифровки" in client2.calls[0]["messages"][-1]["content"]

    client3 = FakeClient(reply)
    wrapped = {"segments": [{"start": 1.0, "end": 3.0, "text": "Текст в обёртке"}]}
    assert choose_moments(wrapped, 0, 20, target_duration=10, client=client3) == result
    assert "Текст в обёртке" in client3.calls[0]["messages"][-1]["content"]

    client4 = FakeClient(reply)
    single = Caption(start=1.0, end=3.0, text="Один субтитр")
    assert choose_moments(single, 0, 20, target_duration=10, client=client4) == result
    assert "Один субтитр" in client4.calls[0]["messages"][-1]["content"]


def test_choose_moments_accepts_completion_dict_from_client():
    content = json.dumps({"clips": [{"start": 2, "end": 12, "reason": "из словаря"}]}, ensure_ascii=False)
    client = FakeClient({"choices": [{"message": {"role": "assistant", "content": content}}]})
    result = choose_moments(SEGMENTS, 0, 30, target_duration=10, client=client)
    assert result == [{"start": 2.0, "end": 12.0, "reason": "из словаря"}]


def test_choose_moments_wraps_client_errors_into_aicut_error():
    with pytest.raises(AICutError, match="Не удалось получить ответ.*бум"):
        choose_moments(SEGMENTS, 0, 30, target_duration=10, client=FakeClient(error=RuntimeError("бум")))

    original = AICutError("Своя понятная ошибка")
    with pytest.raises(AICutError, match="Своя понятная ошибка") as info:
        choose_moments(SEGMENTS, 0, 30, target_duration=10, client=FakeClient(error=original))
    assert info.value is original


@pytest.mark.parametrize("reply", [None, "", "   ", "\n\t "])
def test_choose_moments_empty_answer_raises_aicut_error(reply):
    with pytest.raises(AICutError, match="пуст"):
        choose_moments(SEGMENTS, 0, 30, target_duration=10, client=FakeClient(reply))


@pytest.mark.parametrize(
    "reply",
    [
        '{"clips": []}',
        "{}",
        "[]",
        "[1, 2, 3]",
        '{"clips": "нет"}',
        '{"clips": [{"start": "abc", "end": 5}]}',
        "Не могу помочь с этим запросом.",
        "```json\n{это не json}\n```",
        '{"clips": [{"start": 500, "end": 600, "reason": "вне диапазона"}]}',
        '{"clips": [{"start": 10, "end": 10, "reason": "ноль"}]}',
    ],
)
def test_choose_moments_invalid_or_empty_clips_raise_aicut_error(reply):
    with pytest.raises(AICutError):
        choose_moments(SEGMENTS, 0, 30, target_duration=10, client=FakeClient(reply))


def test_choose_moments_no_transcript_raises_without_calling_client():
    client = FakeClient('{"clips": [{"start": 2, "end": 12, "reason": "ок"}]}')
    with pytest.raises(AICutError, match="расшифровк"):
        choose_moments([], 0, 30, target_duration=10, client=client)
    with pytest.raises(AICutError, match="расшифровк"):
        choose_moments("   ", 0, 30, target_duration=10, client=client)
    assert client.calls == []


def test_choose_moments_invalid_parameters_do_not_call_client():
    client = FakeClient('{"clips": [{"start": 2, "end": 12, "reason": "ок"}]}')
    with pytest.raises(ValueError):
        choose_moments(SEGMENTS, 30, 30, target_duration=10, client=client)
    with pytest.raises(ValueError):
        choose_moments(SEGMENTS, 30, 10, target_duration=10, client=client)
    with pytest.raises(ValueError):
        choose_moments(SEGMENTS, 0, 30, target_duration=0, client=client)
    with pytest.raises(AICutError, match="короче 3"):
        choose_moments(SEGMENTS, 0, 2, target_duration=10, client=client)
    assert choose_moments(SEGMENTS, 0, 30, target_duration=10, max_clips=0, client=client) == []
    assert client.calls == []


def test_choose_moments_missing_api_key_is_clear_error(monkeypatch):
    called: list = []
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: called.append(1))
    with pytest.raises(AICutError, match="API-ключ"):
        choose_moments(SEGMENTS, 0, 30, target_duration=10)
    assert called == []


def test_choose_moments_with_api_key_uses_deepseek_client(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        content = json.dumps({"clips": [{"start": 2, "end": 12, "reason": "через API"}]}, ensure_ascii=False)
        return FakeResponse(200, completion(content))

    monkeypatch.setattr(ai.requests, "post", fake_post)
    result = choose_moments(SEGMENTS, 0, 30, target_duration=10, max_clips=3, api_key="sk-test-key")
    assert result == [{"start": 2.0, "end": 12.0, "reason": "через API"}]
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://api.deepseek.com/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test-key"
    payload = call["json"]
    assert payload["model"] == "deepseek-chat"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][-1]["role"] == "user"
    assert "Первая мысль." in payload["messages"][-1]["content"]
    assert call["timeout"] == 60.0


def test_choose_moments_allows_string_as_client_argument(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return FakeResponse(200, completion('{"clips": [{"start": 2, "end": 12, "reason": "ок"}]}'))

    monkeypatch.setattr(ai.requests, "post", fake_post)
    result = choose_moments(SEGMENTS, 0, 30, 10, 3, "sk-positional")
    assert result == [{"start": 2.0, "end": 12.0, "reason": "ок"}]
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-positional"


def test_choose_moments_reasoner_does_not_force_json_mode(monkeypatch):
    captured: list[dict] = []

    def fake_post(url, **kwargs):
        captured.append(kwargs)
        content = '```json\n{"clips": [{"start": 2, "end": 12, "reason": "ок"}]}\n```'
        return FakeResponse(200, completion(content))

    monkeypatch.setattr(ai.requests, "post", fake_post)
    client = DeepSeekClient(api_key="k", model="deepseek-reasoner")
    result = choose_moments(SEGMENTS, 0, 30, target_duration=10, client=client)
    assert result == [{"start": 2.0, "end": 12.0, "reason": "ок"}]
    assert "response_format" not in captured[0]["json"]
    assert captured[0]["json"]["model"] == "deepseek-reasoner"


def test_choose_moments_rejects_client_without_chat_method():
    with pytest.raises(AICutError, match="chat"):
        choose_moments(SEGMENTS, 0, 30, target_duration=10, client=object())


# ---------------------------------------------------------------------------
# build_transcript_for_ai
# ---------------------------------------------------------------------------


def test_build_transcript_clips_boundaries_and_normalizes_text():
    captions = [
        Caption(start=9.5, end=12.0, text="  после   конца  "),
        Caption(start=-2.0, end=1.0, text="до начала"),
        Caption(start=4.0, end=8.0, text="Второй"),
        Caption(start=0.5, end=3.0, text="  Привет   мир  "),
        Caption(start=3.5, end=4.0, text="   "),
    ]
    result = build_transcript_for_ai(captions, 1.0, 10.0)
    assert result == [
        {"start": 1.0, "end": 3.0, "text": "Привет мир"},
        {"start": 4.0, "end": 8.0, "text": "Второй"},
        {"start": 9.5, "end": 10.0, "text": "после конца"},
    ]
    # Исходные субтитры не изменены.
    assert captions[3].start == 0.5 and captions[3].end == 3.0
    assert captions[1].start == -2.0


def test_build_transcript_accepts_dicts_sorts_and_skips_invalid():
    captions = [
        {"start": 3, "end": 5, "text": "раз"},
        {"start": 2, "end": 4, "text": "два"},
        {"start": "abc", "end": 4, "text": "плохо"},
        {"start": 6, "end": 7, "text": ""},
        {"start": 20, "end": 22, "text": "вне"},
    ]
    result = build_transcript_for_ai(captions, 0, 10)
    assert result == [
        {"start": 2.0, "end": 4.0, "text": "два"},
        {"start": 3.0, "end": 5.0, "text": "раз"},
    ]


def test_build_transcript_empty_and_invalid_input():
    assert build_transcript_for_ai([], 0, 10) == []
    assert build_transcript_for_ai(None, 0, 10) == []
    assert build_transcript_for_ai([Caption(1, 2, "a")], 10, 0) == []
    assert build_transcript_for_ai([Caption(1, 2, "a")], 5, 5) == []
    assert build_transcript_for_ai(Caption(1, 2, "Один"), 0, 10) == [
        {"start": 1.0, "end": 2.0, "text": "Один"}
    ]


# ---------------------------------------------------------------------------
# even_cuts
# ---------------------------------------------------------------------------


def test_even_cuts_exact_division():
    result = even_cuts(0, 90, 30, 3)
    assert result == [
        {"start": 0.0, "end": 30.0, "reason": "Равномерная нарезка"},
        {"start": 30.0, "end": 60.0, "reason": "Равномерная нарезка"},
        {"start": 60.0, "end": 90.0, "reason": "Равномерная нарезка"},
    ]
    assert all(set(item) == {"start", "end", "reason"} for item in result)
    assert all(isinstance(item["reason"], str) and item["reason"] for item in result)


def test_even_cuts_equal_parts_cover_whole_range_without_overlaps():
    result = even_cuts(0, 100, 30, 3)
    assert len(result) == 3
    assert result[0]["start"] == 0.0
    assert result[-1]["end"] == 100.0
    for left, right in zip(result, result[1:]):
        assert left["end"] == right["start"]
    for item in result:
        duration = item["end"] - item["start"]
        assert duration == pytest.approx(100 / 3, abs=0.002)
        assert 30 * 0.65 <= duration <= 30 * 1.35


def test_even_cuts_single_clip_when_target_longer_and_respects_max_clips():
    assert even_cuts(10, 25, 30, 3) == [
        {"start": 10.0, "end": 25.0, "reason": "Равномерная нарезка"}
    ]
    limited = even_cuts(0, 100, 30, 2)
    assert len(limited) == 2
    assert [round(c["end"] - c["start"], 1) for c in limited] == [50.0, 50.0]
    assert even_cuts(0, 100, 10, 3) and len(even_cuts(0, 100, 10, 3)) == 3


def test_even_cuts_rounds_target_count_reasonably():
    result = even_cuts(0, 40, 15, 3)
    assert len(result) == 3
    for item in result:
        duration = item["end"] - item["start"]
        assert duration == pytest.approx(40 / 3, abs=0.002)
        assert 15 * 0.65 <= duration <= 15 * 1.35


def test_even_cuts_keeps_minimum_three_seconds_when_possible():
    # 5 секунд при цели 3 не делим на два клипа по 2.5 с.
    assert even_cuts(0, 5, 3, 10) == [
        {"start": 0.0, "end": 5.0, "reason": "Равномерная нарезка"}
    ]
    result = even_cuts(0, 9.5, 3, 10)
    assert len(result) == 3
    assert all(item["end"] - item["start"] >= 3.0 for item in result)
    for left, right in zip(result, result[1:]):
        assert left["end"] == right["start"]


def test_even_cuts_short_clip_and_zero_limit():
    assert even_cuts(0, 2, 30, 3) == [
        {"start": 0.0, "end": 2.0, "reason": "Равномерная нарезка"}
    ]
    assert even_cuts(0, 30, 10, 0) == []
    assert even_cuts(0, 30, 10, -2) == []


def test_even_cuts_invalid_arguments():
    with pytest.raises(ValueError):
        even_cuts(10, 10, 30)
    with pytest.raises(ValueError):
        even_cuts(10, 0, 30)
    with pytest.raises(ValueError):
        even_cuts(0, 30, 0)
    with pytest.raises(ValueError):
        even_cuts(0, 30, -5)
