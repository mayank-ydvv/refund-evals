import json

import httpx
import pytest
import respx

from agent.config import Settings
from agent.llm import (
    FakeLLM,
    LLMError,
    OpenAICompatibleLLM,
    QuotaExhausted,
    RateLimiter,
    make_llm,
    retry_after,
)
from agent.schemas import RefundDecision
from tests.factories import decision

URL = "https://llm.test/v1/chat/completions"


def ok(content: str, finish: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        },
    )


async def no_sleep(_s: float) -> None:
    return None


def client() -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM("https://llm.test/v1", "k", "m", sleep=no_sleep)


@respx.mock
async def test_structured_output_and_usage() -> None:
    route = respx.post(URL).mock(return_value=ok(decision().model_dump_json()))
    answer, usage = await client().complete("sys", "user", RefundDecision)
    assert answer == decision()
    assert (usage.input_tokens, usage.output_tokens) == (120, 30)
    body = json.loads(route.calls[0].request.content)
    assert body["temperature"] == 0
    assert body["response_format"]["json_schema"]["name"] == "RefundDecision"


@respx.mock
async def test_retries_429_then_succeeds() -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "1"}),
            httpx.Response(503),
            ok(decision().model_dump_json()),
        ]
    )
    answer, _ = await client().complete("s", "u", RefundDecision)
    assert answer.decision == "approve"


@respx.mock
async def test_gives_up_after_max_retries() -> None:
    respx.post(URL).mock(return_value=httpx.Response(429))
    with pytest.raises(LLMError) as err:
        await client().complete("s", "u", RefundDecision)
    assert err.value.status == 429


@respx.mock
async def test_transport_errors_retry_then_raise() -> None:
    respx.post(URL).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(LLMError, match="transport"):
        await client().complete("s", "u", RefundDecision)


@respx.mock
@pytest.mark.parametrize(
    ("response", "match"),
    [
        (httpx.Response(400, text="bad"), "HTTP 400"),
        (ok("{}", finish="length"), "cut off"),
        (ok(""), "empty"),
        (ok('{"decision": "maybe"}'), "validation"),
    ],
)
async def test_bad_replies_raise(response: httpx.Response, match: str) -> None:
    respx.post(URL).mock(return_value=response)
    with pytest.raises(LLMError, match=match):
        await client().complete("s", "u", RefundDecision)


def test_retry_after_header_or_backoff() -> None:
    assert retry_after(httpx.Response(429, headers={"retry-after": "7"}), 0) == 7
    assert retry_after(httpx.Response(429), 2) == 8


async def test_rate_limiter_spaces_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []

    async def fake_sleep(s: float) -> None:
        waits.append(s)

    monkeypatch.setattr("agent.llm.asyncio.sleep", fake_sleep)
    limiter = RateLimiter(rpm=60, clock=lambda: 100.0)
    for _ in range(3):
        await limiter.acquire()
    assert waits == [1.0, 2.0]


async def test_fake_llm_logs_prompts() -> None:
    llm = FakeLLM(lambda _s, _u: decision())
    answer, _ = await llm.complete("s", "u", RefundDecision)
    assert answer == decision() and llm.prompts == [("s", "u")]


def test_make_llm_needs_a_key() -> None:
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        make_llm(Settings(), "m")
    assert make_llm(Settings(llm_api_key="k"), "m").model == "m"  # type: ignore[arg-type]


@respx.mock
async def test_backoff_is_recorded_as_throttle_wait() -> None:
    from agent.llm import THROTTLE_WAIT

    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "3"}),
            ok(decision().model_dump_json()),
        ]
    )
    waits: list[float] = []
    token = THROTTLE_WAIT.set(waits)
    try:
        await client().complete("s", "u", RefundDecision)
    finally:
        THROTTLE_WAIT.reset(token)
    assert waits == [3.0]


@respx.mock
async def test_daily_quota_429_fails_fast_without_retries() -> None:
    body = json.dumps({"error": {"code": 429, "details": [
        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"},
        {"retryDelay": "43099s"},
    ]}})  # fmt: skip
    route = respx.post(URL).mock(return_value=httpx.Response(429, text=body))
    with pytest.raises(QuotaExhausted, match="resets in about 11h"):
        await client().complete("s", "u", RefundDecision)
    assert route.call_count == 1
