"""The single LLM wrapper. Swap providers here; nothing else talks to an LLM API."""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from agent.config import Settings
from agent.schemas import Usage

BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openai": "https://api.openai.com/v1",
}
RETRYABLE = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 4
TIMEOUT_S = 30.0


# Seconds the current task spent waiting on rate limits and retry backoff. The harness sets a
# fresh list per case so throttling can be left out of latency.
THROTTLE_WAIT: ContextVar[list[float] | None] = ContextVar("throttle_wait", default=None)


def note_wait(seconds: float) -> None:
    holder = THROTTLE_WAIT.get()
    if holder is not None:
        holder.append(seconds)


class LLMError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLM(Protocol):
    model: str

    async def complete[M: BaseModel](
        self, system: str, user: str, schema: type[M]
    ) -> tuple[M, Usage]: ...


class RateLimiter:
    """Spaces calls at least 60/rpm seconds apart. One instance is shared by every task, so
    concurrency never exceeds the provider's requests-per-minute quota. O(1) per acquire."""

    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic):
        self._gap = 60.0 / rpm if rpm > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()
        self._clock = clock

    async def acquire(self) -> None:
        async with self._lock:
            now = self._clock()
            wait = max(self._next - now, 0.0)
            self._next = max(now, self._next) + self._gap
        if wait:
            note_wait(wait)
            await asyncio.sleep(wait)


class QuotaExhausted(LLMError):
    """The provider's daily quota is used up: retrying minutes later cannot help."""


DAILY_QUOTA_RE = re.compile(r"PerDay|per day", re.IGNORECASE)
RETRY_DELAY_RE = re.compile(r'"retryDelay":\s*"(\d+)s"')


def daily_quota_error(resp: httpx.Response) -> QuotaExhausted | None:
    """A 429 whose body names a per-day quota (Gemini: GenerateRequestsPerDay...). O(body)."""
    if resp.status_code != 429 or not DAILY_QUOTA_RE.search(resp.text):
        return None
    delay = RETRY_DELAY_RE.search(resp.text)
    when = f"; resets in about {int(delay.group(1)) // 3600}h" if delay else ""
    return QuotaExhausted(f"daily API quota used up{when}", 429)


def retry_after(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait: the server's Retry-After if numeric, else exponential backoff."""
    header = resp.headers.get("retry-after", "")
    return float(header) if header.replace(".", "", 1).isdigit() else 2.0 * 2**attempt


def json_body(model: str, system: str, user: str, schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        },
    }


def parse_choice(data: dict[str, Any]) -> tuple[str, Usage]:
    """Content and token usage from a chat-completions response."""
    usage = data.get("usage") or {}
    tokens = Usage(
        input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0)
    )
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise LLMError("reply cut off at max tokens")
    content = choice["message"].get("content")
    if not content:
        raise LLMError("empty or refused reply")
    return str(content), tokens


class OpenAICompatibleLLM:
    """Chat-completions API with JSON-schema output (Gemini, OpenAI). Temperature 0."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        limiter: RateLimiter | None = None,
        http: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.model = model
        self._url = f"{base_url}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._limiter = limiter or RateLimiter(0)
        self._http = http or httpx.AsyncClient(timeout=TIMEOUT_S)
        self._sleep = sleep

    async def _backoff(self, seconds: float) -> None:
        note_wait(seconds)
        await self._sleep(seconds)

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST with retries on 429/5xx/transport errors, honouring Retry-After."""
        for attempt in range(MAX_RETRIES + 1):
            await self._limiter.acquire()
            try:
                resp = await self._http.post(self._url, json=body, headers=self._headers)
            except httpx.TransportError as exc:
                if attempt == MAX_RETRIES:
                    raise LLMError(f"transport: {type(exc).__name__}") from exc
                await self._backoff(2.0 * 2**attempt)
                continue
            if quota := daily_quota_error(resp):
                raise quota
            if resp.status_code in RETRYABLE and attempt < MAX_RETRIES:
                await self._backoff(retry_after(resp, attempt))
                continue
            if resp.is_error:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:400]}", resp.status_code)
            return dict(resp.json())
        raise AssertionError("unreachable")  # pragma: no cover

    async def complete[M: BaseModel](
        self, system: str, user: str, schema: type[M]
    ) -> tuple[M, Usage]:
        content, usage = parse_choice(await self._post(json_body(self.model, system, user, schema)))
        try:
            return schema.model_validate_json(content), usage
        except ValidationError as exc:
            raise LLMError(f"output failed {schema.__name__} validation") from exc

    async def aclose(self) -> None:
        await self._http.aclose()


class FakeLLM:
    """Test double: `respond(system, user)` builds the answer. Logs every prompt."""

    def __init__(self, respond: Callable[[str, str], BaseModel], model: str = "fake"):
        self.model = model
        self._respond = respond
        self.prompts: list[tuple[str, str]] = []

    async def complete[M: BaseModel](
        self, system: str, user: str, schema: type[M]
    ) -> tuple[M, Usage]:
        self.prompts.append((system, user))
        answer = schema.model_validate(self._respond(system, user).model_dump())
        return answer, Usage(input_tokens=len(system + user) // 4, output_tokens=50)


def make_llm(settings: Settings, model: str, limiter: RateLimiter | None = None) -> LLM:
    """Real client for `model`; share `limiter` between agent and judge (same quota)."""
    key = settings.llm_api_key.get_secret_value()
    if not key:
        raise LLMError("LLM_API_KEY is not set (see .env.example)")
    limiter = limiter or RateLimiter(settings.llm_rpm)
    return OpenAICompatibleLLM(BASE_URLS[settings.llm_provider], key, model, limiter)
