import sys
import types

import pytest

from agent.graph import Agent
from agent.tracing import TraceHandle, traced
from evals.harness import RunMeta, oracle_llm, run_suite, select_cases

META = RunMeta(run_id="t", git_commit="a", prompt_ver="agent_v1", dataset_ver="d",
               suite="smoke", model="fake")  # fmt: skip


def test_off_is_a_no_op() -> None:
    with traced("off", "x") as handle:
        assert handle.callbacks == [] and handle.url() is None


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError, match="TRACING"), traced("datadog", "x"):
        pass


def test_langsmith_url_comes_from_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tracer:
        def get_run_url(self) -> str:
            return "https://smith/run/1"

    assert TraceHandle(tracer=Tracer()).url() == "https://smith/run/1"


def test_langfuse_url_from_handler_trace_id(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        def get_trace_url(self, *, trace_id: str) -> str:
            return f"https://langfuse/trace/{trace_id}"

    fake = types.ModuleType("langfuse")
    fake.get_client = lambda: Client()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langfuse", fake)
    handler = types.SimpleNamespace(last_trace_id="abc")
    assert TraceHandle(callbacks=[handler]).url() == "https://langfuse/trace/abc"


def test_url_errors_never_raise() -> None:
    class Broken:
        def get_run_url(self) -> str:
            raise RuntimeError("no network")

    assert TraceHandle(tracer=Broken()).url() is None


async def test_harness_stores_trace_url(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    seen: list[list[object]] = []

    class Handle(TraceHandle):
        def url(self) -> str:
            return "https://trace/1"

    @contextmanager
    def fake_traced(mode: str, name: str):  # type: ignore[no-untyped-def]
        assert mode == "langsmith" and name.startswith("t/")
        handle = Handle(callbacks=[])
        seen.append(handle.callbacks)
        yield handle

    monkeypatch.setattr("evals.harness.traced", fake_traced)
    cases, _ = select_cases("smoke")
    rows = await run_suite(Agent(oracle_llm(cases)), cases, META, tracing="langsmith")
    assert all(r.trace_url == "https://trace/1" for r in rows) and len(seen) == 15
