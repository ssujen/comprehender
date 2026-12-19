"""Tests for OllamaOpenAIClient native /api/chat, OpenAI fallback, and truncation retries."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from comprehender.config import Settings
from comprehender.llm import OllamaOpenAIClient, extract_json_payload
from comprehender.models import CastExtractionResult


def _mock_response(status_code: int, payload: Any, text: str | None = None) -> httpx.Response:
    req = httpx.Request("POST", "http://localhost:11434/api/chat")
    if isinstance(payload, dict):
        return httpx.Response(status_code, json=payload, request=req)
    return httpx.Response(status_code, text=text or str(payload), request=req)


def test_extract_json_payload_strips_think_tags_with_braces() -> None:
    raw = (
        "<think>Let's format {example: wrong} carefully before answering.</think>\n"
        '{"characters": [{"name": "Elizabeth Bennet"}], "organizations": []}'
    )
    assert (
        extract_json_payload(raw)
        == '{"characters": [{"name": "Elizabeth Bennet"}], "organizations": []}'
    )


def test_ollama_native_chat_sends_num_ctx_num_predict_and_think(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_posts: list[dict[str, Any]] = []

    def fake_get(url: str, timeout: float = 2.0) -> httpx.Response:
        assert url == "http://localhost:11434/api/version"
        return _mock_response(200, {"version": "0.32.9"})

    def fake_post(url: str, json: dict[str, Any], timeout: float = 180.0) -> httpx.Response:
        assert url == "http://localhost:11434/api/chat"
        captured_posts.append(json)
        return _mock_response(
            200,
            {
                "done_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": '{"characters": [{"name": "Jane Austen"}], "organizations": []}',
                },
            },
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)

    settings = Settings(
        llm_base_url="http://localhost:11434/v1",
        llm_num_ctx=16384,
        llm_max_tokens=4096,
        llm_think=False,
    )
    client = OllamaOpenAIClient(settings)
    result = client.complete_structured("sys", "user", CastExtractionResult)

    assert len(result.characters) == 1
    assert result.characters[0].name == "Jane Austen"
    assert len(captured_posts) == 1
    body = captured_posts[0]
    assert body["think"] is False
    assert body["options"]["num_ctx"] == 16384
    assert body["options"]["num_predict"] == 4096
    assert isinstance(body["format"], dict)


def test_ollama_native_chat_downgrades_when_think_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    monkeypatch.setattr(
        httpx, "get", lambda url, timeout=2.0: _mock_response(200, {"version": "0.10.0"})
    )

    def fake_post(url: str, json: dict[str, Any], timeout: float = 180.0) -> httpx.Response:
        calls.append(dict(json))
        if "think" in json:
            return _mock_response(400, "model does not support think parameter")
        return _mock_response(
            200,
            {
                "done_reason": "stop",
                "message": {"role": "assistant", "content": '{"characters": [], "organizations": []}'},
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    client = OllamaOpenAIClient(Settings())
    result = client.complete_structured("sys", "user", CastExtractionResult)
    assert result.characters == []
    assert len(calls) == 2
    assert "think" in calls[0]
    assert "think" not in calls[1]


def test_openai_fallback_when_not_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx, "get", lambda url, timeout=2.0: _mock_response(404, "not found")
    )

    captured_kwargs: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_kwargs.append(kwargs)
            msg = SimpleNamespace(
                content='{"characters": [{"name": "Darcy"}], "organizations": []}'
            )
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice])

    client = OllamaOpenAIClient(Settings(llm_base_url="https://api.example.com/v1"))
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))  # type: ignore[assignment]

    result = client.complete_structured("sys", "user", CastExtractionResult)
    assert [c.name for c in result.characters] == ["Darcy"]
    assert captured_kwargs[0]["max_tokens"] == 4096
    assert captured_kwargs[0]["reasoning_effort"] == "none"


def test_truncation_retry_resets_messages_and_handles_empty_length_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_messages: list[list[dict[str, str]]] = []
    responses = [
        ("", "length"),
        ('{"characters": [{"name": "George Allen"', "length"),
        ('{"characters": [{"name": "George Allen"}], "organizations": []}', "stop"),
    ]

    def fake_chat(
        messages: list[dict[str, str]], response_model: type[Any]
    ) -> tuple[str, str]:
        seen_messages.append(list(messages))
        return responses.pop(0)

    client = OllamaOpenAIClient(Settings(llm_max_retries=3))
    monkeypatch.setattr(client, "_chat_completion", fake_chat)

    result = client.complete_structured("sys", "user", CastExtractionResult)
    assert [c.name for c in result.characters] == ["George Allen"]
    assert len(seen_messages) == 3
    # Attempt 2 & 3 should NOT grow unbounded or echo the truncated JSON blob
    assert len(seen_messages[1]) == 3
    assert len(seen_messages[2]) == 3
    assert all(m["role"] != "assistant" for m in seen_messages[2])


def test_ollama_vision_structured_sends_images_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(
        httpx, "get", lambda url, timeout=2.0: _mock_response(200, {"version": "0.32.9"})
    )

    def fake_post(url: str, json: dict[str, Any], timeout: float = 180.0) -> httpx.Response:
        captured.append(json)
        return _mock_response(
            200,
            {
                "done_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": (
                        '{"scene_summary": "森に立つ青年", "characters_visible": ["黒髪の青年"], '
                        '"setting_and_atmosphere": "霧の森", "visible_text": []}'
                    ),
                },
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    from comprehender.models import VisualSceneNotes

    client = OllamaOpenAIClient(Settings(llm_base_url="http://localhost:11434/v1"))
    notes = client.complete_vision_structured("sys", "user", ["abc123"], VisualSceneNotes)
    assert notes.scene_summary == "森に立つ青年"
    assert notes.characters_visible == ["黒髪の青年"]
    assert captured[0]["messages"][1]["images"] == ["abc123"]


def test_settings_for_story_llm_and_embed_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    s = Settings(
        llm_base_url="http://localhost:11434/v1",
        llm_model="gemma4:e4b",
        story_llm_model="gemma4:27b",
        story_llm_temperature=0.85,
        embedding_model="nomic-embed-text",
    )
    story_s = s.for_story_llm()
    assert story_s.llm_model == "gemma4:27b"
    assert story_s.llm_temperature == 0.85
    assert story_s.llm_base_url == "http://localhost:11434/v1"

    def fake_post(url: str, json: dict[str, Any], timeout: float = 30.0) -> httpx.Response:
        assert url == "http://localhost:11434/api/embed"
        return _mock_response(200, {"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]})

    monkeypatch.setattr(httpx, "post", fake_post)
    client = OllamaOpenAIClient(s)
    vecs = client.embed_texts(["alpha", "beta"])
    assert vecs == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_complete_text_strips_think_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx, "get", lambda url, timeout=2.0: _mock_response(200, {"version": "0.32.9"})
    )
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, json, timeout=180.0: _mock_response(
            200,
            {
                "done_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "<think>plan scene</think>The rain fell softly over Cloudspire.",
                },
            },
        ),
    )
    client = OllamaOpenAIClient(Settings(llm_base_url="http://localhost:11434/v1"))
    prose = client.complete_text("sys", "draft")
    assert prose == "The rain fell softly over Cloudspire."
