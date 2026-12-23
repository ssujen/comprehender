"""Ollama (native /api/chat), OpenAI-compatible, and Google Cloud Vertex AI LLM client."""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, Protocol, TypeVar
from urllib.parse import urlparse

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from comprehender.config import Settings

T = TypeVar("T", bound=BaseModel)

_VERTEX_ADC_SENTINELS = frozenset(
    {"", "adc", "auto", "gcloud", "vertex", "vertex-adc", "ollama", "your_gcp_access_token"}
)


def is_vertex_ai_url(base_url: str) -> bool:
    """Return True if `base_url` points to a Google Cloud Vertex AI endpoint."""
    host = (urlparse(base_url.strip()).hostname or "").lower()
    return host == "aiplatform.googleapis.com" or host.endswith("-aiplatform.googleapis.com")


def uses_vertex_adc(base_url: str, api_key: str) -> bool:
    """Return True when Vertex AI should authenticate via GCP ADC / gcloud instead of a static key."""
    return is_vertex_ai_url(base_url) and api_key.strip().lower() in _VERTEX_ADC_SENTINELS


class _VertexTokenProvider:
    """Thread-safe Google Cloud OAuth2 access token provider with automatic refresh."""

    _SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
    _REFRESH_MARGIN_SECONDS = 120.0
    _GCLOUD_CACHE_SECONDS = 2700.0  # 45 minutes (GCP OAuth2 tokens expire after 60 minutes)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._credentials: Any = None
        self._gcloud_token: str | None = None
        self._gcloud_expires_at: float = 0.0

    def _refresh_via_google_auth(self) -> str:
        import google.auth
        import google.auth.transport.requests

        if self._credentials is None:
            self._credentials, _ = google.auth.default(scopes=list(self._SCOPES))

        creds = self._credentials
        needs_refresh = not getattr(creds, "token", None) or not getattr(creds, "valid", False)
        if not needs_refresh:
            expiry = getattr(creds, "expiry", None)
            if expiry is not None:
                now = datetime.now(UTC)
                exp_dt = expiry.replace(tzinfo=UTC) if expiry.tzinfo is None else expiry
                if (exp_dt - now).total_seconds() < self._REFRESH_MARGIN_SECONDS:
                    needs_refresh = True

        if needs_refresh:
            creds.refresh(google.auth.transport.requests.Request())

        token = getattr(creds, "token", None)
        if not token:
            raise RuntimeError("google-auth returned an empty access token.")
        return str(token)

    def _refresh_via_gcloud(self) -> str:
        now = time.monotonic()
        if self._gcloud_token and now < self._gcloud_expires_at:
            return self._gcloud_token

        last_err = ""
        for cmd in (
            ["gcloud", "auth", "application-default", "print-access-token"],
            ["gcloud", "auth", "print-access-token"],
        ):
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
            except FileNotFoundError as exc:
                last_err = str(exc)
                break
            except subprocess.TimeoutExpired as exc:
                last_err = f"Timed out running {' '.join(cmd)}: {exc}"
                continue

            token = proc.stdout.strip()
            if proc.returncode == 0 and token:
                self._gcloud_token = token
                self._gcloud_expires_at = now + self._GCLOUD_CACHE_SECONDS
                return token
            last_err = proc.stderr.strip() or f"exit code {proc.returncode}"

        raise RuntimeError(last_err or "gcloud did not return an access token")

    def get_token(self) -> str:
        """Return a fresh Google Cloud OAuth2 access token via ADC or gcloud fallback."""
        with self._lock:
            adc_error: Exception | None = None
            try:
                return self._refresh_via_google_auth()
            except Exception as exc:  # noqa: BLE001
                adc_error = exc

            try:
                return self._refresh_via_gcloud()
            except Exception as gcloud_exc:
                raise RuntimeError(
                    "Unable to obtain a Google Cloud access token for Vertex AI. "
                    "Run `gcloud auth application-default login` (or `gcloud auth login`), "
                    "or set a valid access token in COMPREHENDER_STORY_LLM_API_KEY. "
                    f"(ADC error: {adc_error}; gcloud fallback: {gcloud_exc})"
                ) from gcloud_exc

_RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.NetworkError,
)


class StructuredLLM(Protocol):
    """Minimal protocol for structured LLM completion (easy to mock in tests)."""

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T: ...

    def check_health(self) -> tuple[bool, str]: ...


class StoryLLM(StructuredLLM, Protocol):
    """Protocol for Storyteller Agent LLM supporting both structured plans and prose streaming."""

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str: ...

    def stream_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]: ...


def extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object string from raw LLM output, stripping thinking blocks and fences."""
    # Strip <think>...</think> reasoning blocks if a backend includes them inline
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not text:
        return "{}"

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # Fast path if already valid JSON object
    if text.startswith("{") and text.endswith("}"):
        return text

    # Find outermost balanced JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text


class OllamaOpenAIClient:
    """Client talking to local Ollama (native /api/chat for num_ctx/think control) or OpenAI-compatible APIs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._is_vertex_ai = is_vertex_ai_url(settings.llm_base_url)
        self._vertex_token_provider: _VertexTokenProvider | None = (
            _VertexTokenProvider()
            if uses_vertex_adc(settings.llm_base_url, settings.llm_api_key)
            else None
        )
        api_key_arg: Any = (
            self._vertex_token_provider.get_token
            if self._vertex_token_provider is not None
            else settings.llm_api_key
        )
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=api_key_arg,
            timeout=settings.llm_timeout,
        )
        self._supports_json_schema = True
        self._supports_think_param = True
        self._supports_reasoning_effort = True
        self._supports_native_tools = True
        self._use_ollama_native: bool | None = None
        self._retry_max_tokens_override: int | None = None

    def _ollama_root(self) -> str:
        base = self.settings.llm_base_url.rstrip("/")
        return base.removesuffix("/v1")

    def _detect_ollama_native(self) -> bool:
        """Detect whether the configured base URL is backed by an Ollama server supporting /api/chat."""
        if self._use_ollama_native is not None:
            return self._use_ollama_native
        if self._is_vertex_ai:
            self._use_ollama_native = False
            return False
        root = self._ollama_root()
        with contextlib.suppress(Exception):
            resp = httpx.get(f"{root}/api/version", timeout=2.0)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, dict) and "version" in body:
                    self._use_ollama_native = True
                    return True
        self._use_ollama_native = False
        return False

    def check_health(self) -> tuple[bool, str]:
        """Verify LLM endpoint reachability and check whether the configured model/auth is ready."""
        if self._is_vertex_ai:
            if self._vertex_token_provider is not None:
                try:
                    self._vertex_token_provider.get_token()
                except Exception as exc:  # noqa: BLE001
                    return False, f"Vertex AI auth failed for {self.settings.llm_base_url}: {exc}"

            auth_mode = (
                "GCP ADC auto-refresh" if self._vertex_token_provider is not None else "static token"
            )
            try:
                models = self.client.models.list()
                available = [m.id for m in models.data]
                target = self.settings.llm_model
                if not available or target in available:
                    return (
                        True,
                        (
                            f"Connected to Vertex AI {self.settings.llm_base_url} "
                            f"(model '{target}', {auth_mode})"
                        ),
                    )
            except APIStatusError as exc:
                if exc.status_code in {401, 403}:
                    return (
                        False,
                        (
                            f"Vertex AI auth/permission error ({exc.status_code}) at "
                            f"{self.settings.llm_base_url}: {exc.message}"
                        ),
                    )
                if exc.status_code in {404, 405, 501}:
                    return (
                        True,
                        (
                            f"Vertex AI endpoint ready at {self.settings.llm_base_url} "
                            f"(model '{self.settings.llm_model}', {auth_mode})"
                        ),
                    )
                return (
                    False,
                    f"Vertex AI error ({exc.status_code}) at {self.settings.llm_base_url}: {exc}",
                )
            except Exception as exc:  # noqa: BLE001
                return False, f"Cannot reach Vertex AI at {self.settings.llm_base_url}: {exc}"

            return (
                True,
                (
                    f"Vertex AI endpoint ready at {self.settings.llm_base_url} "
                    f"(model '{self.settings.llm_model}', {auth_mode})"
                ),
            )
        try:
            models = self.client.models.list()
            available = [m.id for m in models.data]
            target = self.settings.llm_model
            if target in available or any(m.startswith(f"{target}:") for m in available):
                return True, f"Connected to {self.settings.llm_base_url} (model '{target}' ready)"
            if available:
                sample = ", ".join(available[:6])
                return (
                    False,
                    (
                        f"Ollama reachable at {self.settings.llm_base_url}, but model '{target}' not found. "
                        f"Available: {sample}. Run `ollama pull {target}`."
                    ),
                )
            return (
                False,
                (
                    f"Ollama reachable at {self.settings.llm_base_url}, but no models are installed. "
                    f"Run `ollama pull {target}`."
                ),
            )
        except Exception as exc:  # noqa: BLE001
            # Fallback probe to Ollama native /api/tags in case /v1/models behaves differently
            root = self._ollama_root()
            with contextlib.suppress(Exception):
                resp = httpx.get(f"{root}/api/tags", timeout=5.0)
                if resp.status_code == 200:
                    names = [m.get("name", "") for m in resp.json().get("models", [])]
                    if self.settings.llm_model in names:
                        return True, f"Connected to {root} (model '{self.settings.llm_model}' ready)"
                    return (
                        False,
                        (
                            f"Ollama reachable at {root}, but '{self.settings.llm_model}' not pulled. "
                            f"Available: {', '.join(names[:6]) or 'none'}."
                        ),
                    )
            return False, f"Cannot reach Ollama at {self.settings.llm_base_url}: {exc}"

    def _ollama_native_chat(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
    ) -> tuple[str, str]:
        """Call Ollama's native /api/chat so `options.num_ctx`, `num_predict`, and `think` are honored."""
        root = self._ollama_root()
        for _ in range(3):
            payload: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": messages,
                "stream": False,
                "format": schema if self._supports_json_schema else "json",
                "options": {
                    "temperature": self.settings.llm_temperature,
                    "num_ctx": self.settings.llm_num_ctx,
                    "num_predict": self._retry_max_tokens_override or self.settings.llm_max_tokens,
                },
            }
            if self._supports_think_param:
                payload["think"] = self.settings.llm_think

            resp = httpx.post(
                f"{root}/api/chat",
                json=payload,
                timeout=self.settings.llm_timeout,
            )
            if resp.status_code in {404, 405}:
                self._use_ollama_native = False
                return self._openai_chat_completion(messages, schema, "StructuredOutput")
            if resp.status_code == 400:
                err_text = resp.text.lower()
                if self._supports_think_param and "think" in err_text:
                    self._supports_think_param = False
                    continue
                if self._supports_json_schema and ("format" in err_text or "schema" in err_text):
                    self._supports_json_schema = False
                    continue
                if self._supports_think_param:
                    self._supports_think_param = False
                    continue
                if self._supports_json_schema:
                    self._supports_json_schema = False
                    continue
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message") or {}
            content = str(msg.get("content") or "")
            finish_reason = str(data.get("done_reason") or "stop")
            return content, finish_reason

        raise RuntimeError(f"Ollama /api/chat rejected structured request for {self.settings.llm_model}")

    def _openai_chat_completion(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        schema_name: str,
    ) -> tuple[str, str]:
        """Call an OpenAI-compatible /v1/chat/completions endpoint with graceful capability fallbacks."""
        # Convert Ollama-style `images` field on user messages into OpenAI multimodal content blocks
        oai_messages: list[dict[str, Any]] = []
        for msg in messages:
            imgs = msg.get("images")
            if imgs:
                content_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": str(msg.get("content") or "")}
                ]
                for img_b64 in imgs:
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        }
                    )
                oai_messages.append({"role": msg["role"], "content": content_parts})
            else:
                oai_messages.append({"role": msg["role"], "content": msg.get("content", "")})

        for _ in range(3):
            response_format: dict[str, Any]
            if self._supports_json_schema:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": schema,
                    },
                }
            else:
                response_format = {"type": "json_object"}

            kwargs: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": oai_messages,
                "temperature": self.settings.llm_temperature,
                "max_tokens": self._retry_max_tokens_override or self.settings.llm_max_tokens,
                "response_format": response_format,
            }
            if not self.settings.llm_think and self._supports_reasoning_effort:
                kwargs["reasoning_effort"] = "none"

            try:
                completion = self.client.chat.completions.create(**kwargs)
                choice = completion.choices[0]
                content = choice.message.content or ""
                finish_reason = choice.finish_reason or "stop"
                return content, finish_reason
            except BadRequestError as exc:
                err_text = str(exc).lower()
                if self._supports_reasoning_effort and (
                    "reasoning" in err_text or "unrecognized" in err_text or "extra" in err_text
                ):
                    self._supports_reasoning_effort = False
                    continue
                if self._supports_json_schema:
                    self._supports_json_schema = False
                    continue
                if self._supports_reasoning_effort:
                    self._supports_reasoning_effort = False
                    continue
                raise

        raise RuntimeError(
            f"OpenAI-compatible endpoint rejected structured request for {self.settings.llm_model}"
        )

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        response_model: type[BaseModel],
    ) -> tuple[str, str]:
        schema = response_model.model_json_schema()
        if self._detect_ollama_native():
            return self._ollama_native_chat(messages, schema)
        return self._openai_chat_completion(messages, schema, response_model.__name__)

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Request strict JSON matching `response_model`, with automatic validation repair retries."""
        return self._complete_with_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            images_b64=None,
        )

    def complete_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_b64: list[str],
        response_model: type[T],
    ) -> T:
        """Request strict JSON matching `response_model` from text + base64 JPEG/PNG images."""
        return self._complete_with_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            images_b64=images_b64,
        )

    def _complete_with_messages(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        images_b64: list[str] | None,
    ) -> T:
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        enriched_system = (
            f"{system_prompt.strip()}\n\n"
            "OUTPUT RULES:\n"
            "- Respond ONLY with a single valid, compact JSON object matching the required schema (avoid excess whitespace/indentation).\n"
            "- Keep summaries and descriptions concise (1 short sentence each).\n"
            "- Do not include markdown prose, explanations, or comments outside JSON.\n"
            f"- JSON Schema: {schema_json}"
        )

        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if images_b64:
            user_msg["images"] = images_b64

        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": enriched_system},
            user_msg,
        ]
        messages = list(base_messages)

        last_error: Exception | None = None
        last_finish_reason = "unknown"
        last_raw_snippet = ""
        current_max_tokens = self.settings.llm_max_tokens
        try:
            for attempt in range(self.settings.llm_max_retries):
                self._retry_max_tokens_override = current_max_tokens
                raw_text, finish_reason = self._chat_completion(messages, response_model)
                last_finish_reason = finish_reason
                try:
                    if not raw_text.strip() and finish_reason == "length":
                        raise ValueError(
                            "Model hit token limit (finish_reason='length') before emitting JSON output."
                        )
                    payload = extract_json_payload(raw_text)
                    parsed = json.loads(payload)
                    return response_model.model_validate(parsed)
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    last_error = exc
                    last_raw_snippet = raw_text.strip()[:200]
                    if attempt + 1 >= self.settings.llm_max_retries:
                        break
                    if finish_reason == "length":
                        # Bump max_tokens and demand compact JSON with capped array sizes so it completes cleanly.
                        current_max_tokens = min(int(current_max_tokens * 2), 16384)
                        messages = [
                            *base_messages,
                            {
                                "role": "user",
                                "content": (
                                    "Your previous JSON response was cut off at the token limit before finishing. "
                                    "Return ONLY a single complete, MINIFIED (single-line, no pretty indentation) valid JSON object matching the schema. "
                                    "Include at most the 5 most important items per array and keep every summary to <= 15 words so the JSON closes cleanly."
                                ),
                            },
                        ]
                    else:
                        echoed = (
                            raw_text
                            if len(raw_text) <= 4000
                            else f"{raw_text[:2000]}\n...[truncated]...\n{raw_text[-1000:]}"
                        )
                        messages.append({"role": "assistant", "content": echoed})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous JSON failed validation with error:\n{exc}\n\n"
                                    "Fix the JSON and return ONLY a single valid JSON object matching the schema."
                                ),
                            }
                        )
        finally:
            self._retry_max_tokens_override = None

        detail = f" (finish_reason={last_finish_reason}"
        if last_raw_snippet:
            detail += f", raw_head={last_raw_snippet!r}"
        detail += ")"
        raise RuntimeError(
            f"Failed to obtain valid {response_model.__name__} from {self.settings.llm_model} "
            f"after {self.settings.llm_max_retries} attempts: {last_error}{detail}"
        )

    # -----------------------------------------------------------------------
    # Free-form creative prose generation, streaming, and embeddings
    # -----------------------------------------------------------------------

    @staticmethod
    def _strip_think_blocks(text: str) -> str:
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate free-form prose (no JSON schema lock), stripping any inline think blocks."""
        temp = self.settings.llm_temperature if temperature is None else temperature
        tok_limit = self.settings.llm_max_tokens if max_tokens is None else max_tokens
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt},
        ]

        if self._detect_ollama_native():
            root = self._ollama_root()
            for _ in range(2):
                payload: dict[str, Any] = {
                    "model": self.settings.llm_model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": temp,
                        "num_ctx": self.settings.llm_num_ctx,
                        "num_predict": tok_limit,
                    },
                }
                if self._supports_think_param:
                    payload["think"] = self.settings.llm_think
                resp = httpx.post(
                    f"{root}/api/chat",
                    json=payload,
                    timeout=self.settings.llm_timeout,
                )
                if resp.status_code == 400 and self._supports_think_param:
                    self._supports_think_param = False
                    continue
                if resp.status_code in {404, 405}:
                    self._use_ollama_native = False
                    break
                resp.raise_for_status()
                content = str((resp.json().get("message") or {}).get("content") or "")
                return self._strip_think_blocks(content)

        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tok_limit,
        }
        if not self.settings.llm_think and self._supports_reasoning_effort:
            kwargs["reasoning_effort"] = "none"
        try:
            completion = self.client.chat.completions.create(**kwargs)
        except BadRequestError:
            kwargs.pop("reasoning_effort", None)
            self._supports_reasoning_effort = False
            completion = self.client.chat.completions.create(**kwargs)
        content = completion.choices[0].message.content or ""
        return self._strip_think_blocks(content)

    def stream_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream free-form prose chunks for live Web Studio / CLI output."""
        temp = self.settings.llm_temperature if temperature is None else temperature
        tok_limit = self.settings.llm_max_tokens if max_tokens is None else max_tokens
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt},
        ]

        if self._detect_ollama_native():
            root = self._ollama_root()
            payload: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": temp,
                    "num_ctx": self.settings.llm_num_ctx,
                    "num_predict": tok_limit,
                },
            }
            if self._supports_think_param:
                payload["think"] = self.settings.llm_think
            with (
                contextlib.suppress(Exception),
                httpx.stream(
                    "POST",
                    f"{root}/api/chat",
                    json=payload,
                    timeout=self.settings.llm_timeout,
                ) as resp,
            ):
                if resp.status_code == 200:
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        with contextlib.suppress(json.JSONDecodeError):
                            chunk = json.loads(line)
                            token = str((chunk.get("message") or {}).get("content") or "")
                            if token:
                                yield token
                    return

        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tok_limit,
            "stream": True,
        }
        if not self.settings.llm_think and self._supports_reasoning_effort:
            kwargs["reasoning_effort"] = "none"
        try:
            stream = self.client.chat.completions.create(**kwargs)
        except BadRequestError:
            kwargs.pop("reasoning_effort", None)
            self._supports_reasoning_effort = False
            stream = self.client.chat.completions.create(**kwargs)
        for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta
            token = getattr(delta, "content", None) or ""
            if token:
                yield token

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible chat completions with native `tools`.

        Returns a dict with:
        - `supported`: False if the endpoint rejected native tool calling (caller should fall back to JSON mode)
        - `content`: assistant text content (stripped of inline `<think>` blocks)
        - `tool_calls`: list of `{id, name, arguments_raw}` dicts
        - `finish_reason`: completion finish reason
        """
        if not self._supports_native_tools:
            return {"supported": False, "content": "", "tool_calls": [], "finish_reason": "fallback"}

        temp = self.settings.llm_temperature if temperature is None else temperature
        tok_limit = self.settings.llm_max_tokens if max_tokens is None else max_tokens

        for _ in range(2):
            kwargs: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": temp,
                "max_tokens": tok_limit,
            }
            if not self.settings.llm_think and self._supports_reasoning_effort:
                kwargs["reasoning_effort"] = "none"

            try:
                completion = self.client.chat.completions.create(**kwargs)
                choice = completion.choices[0]
                msg = choice.message
                raw_calls = getattr(msg, "tool_calls", None) or []
                parsed_calls: list[dict[str, Any]] = []
                for idx, tc in enumerate(raw_calls):
                    fn = getattr(tc, "function", None)
                    if fn is None and isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        tc_id = str(tc.get("id") or f"call_{idx}")
                        fn_name = str(fn.get("name") or "")
                        fn_args = str(fn.get("arguments") or "{}")
                    else:
                        tc_id = str(getattr(tc, "id", None) or f"call_{idx}")
                        fn_name = str(getattr(fn, "name", "") or "")
                        fn_args = str(getattr(fn, "arguments", "{}") or "{}")
                    if fn_name:
                        parsed_calls.append(
                            {"id": tc_id, "name": fn_name, "arguments_raw": fn_args}
                        )
                content = self._strip_think_blocks(str(getattr(msg, "content", None) or ""))
                return {
                    "supported": True,
                    "content": content,
                    "tool_calls": parsed_calls,
                    "finish_reason": str(choice.finish_reason or "stop"),
                }
            except BadRequestError as exc:
                err_text = str(exc).lower()
                if self._supports_reasoning_effort and (
                    "reasoning" in err_text or "unrecognized" in err_text or "extra" in err_text
                ):
                    self._supports_reasoning_effort = False
                    continue
                if any(
                    tok in err_text
                    for tok in ("tool", "function", "does not support", "unsupported", "invalid_request")
                ):
                    self._supports_native_tools = False
                    return {
                        "supported": False,
                        "content": "",
                        "tool_calls": [],
                        "finish_reason": "fallback",
                    }
                raise
            except APIStatusError as exc:
                if exc.status_code in {400, 404, 422, 501}:
                    self._supports_native_tools = False
                    return {
                        "supported": False,
                        "content": "",
                        "tool_calls": [],
                        "finish_reason": "fallback",
                    }
                raise

        self._supports_native_tools = False
        return {"supported": False, "content": "", "tool_calls": [], "finish_reason": "fallback"}

    def embed_texts(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]] | None:
        """Compute dense embeddings via Ollama /api/embed or OpenAI /v1/embeddings.

        Returns None gracefully if embeddings are disabled or the model is unavailable.
        """
        emb_model = (model if model is not None else self.settings.embedding_model or "").strip()
        if not emb_model or not texts:
            return None

        emb_base = (
            self.settings.embedding_base_url.strip()
            if self.settings.embedding_base_url and self.settings.embedding_base_url.strip()
            else self.settings.llm_base_url
        )
        root = emb_base.rstrip("/").removesuffix("/v1")

        # Try Ollama native /api/embed first
        with contextlib.suppress(Exception):
            resp = httpx.post(
                f"{root}/api/embed",
                json={"model": emb_model, "input": texts},
                timeout=30.0,
            )
            if resp.status_code == 200:
                body = resp.json()
                embeddings = body.get("embeddings")
                if isinstance(embeddings, list) and len(embeddings) == len(texts):
                    return [[float(x) for x in vec] for vec in embeddings]

        # Fallback to OpenAI-compatible /v1/embeddings
        with contextlib.suppress(Exception):
            emb_client = (
                self.client
                if emb_base == self.settings.llm_base_url
                else OpenAI(
                    base_url=emb_base,
                    api_key=self.settings.llm_api_key,
                    timeout=30.0,
                )
            )
            resp_oai = emb_client.embeddings.create(model=emb_model, input=texts)
            if len(resp_oai.data) == len(texts):
                return [[float(x) for x in item.embedding] for item in resp_oai.data]

        return None
