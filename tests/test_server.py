import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from agent.config import Settings
from agent.llm import FakeLLM, LLMError
from agent.schemas import RefundDecision
from evals import store
from evals.harness import make_llms
from evals.loader import Case
from server.app import create_app
from server.jobs import should_abort

OFFLINE = Settings(database_url=None)


def oracle_factory(mode: str, cases: list[Case]) -> tuple[Any, Any]:
    return make_llms("oracle", cases, OFFLINE)


def failing_factory(mode: str, cases: list[Case]) -> tuple[Any, Any]:
    def boom(_s: str, _u: str) -> RefundDecision:
        raise LLMError("HTTP 429: quota", status=429)

    return FakeLLM(boom), FakeLLM(boom)


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    return tmp_path


def client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def wait_for_job(c: httpx.AsyncClient) -> dict[str, Any]:
    for _ in range(200):
        job = (await c.get("/api/job")).json()
        if job["status"] != "running":
            return job
        await asyncio.sleep(0.02)
    raise AssertionError("run did not finish")


async def test_run_from_the_web_matches_the_cli(results_dir: Path) -> None:
    async with client(create_app(OFFLINE, oracle_factory)) as c:
        opts = (await c.get("/api/options")).json()
        assert "agent_v1" in opts["prompts"] and opts["has_api_key"] is False
        started = await c.post("/api/runs", json={"suite": "smoke", "llm": "oracle"})
        assert started.status_code == 202
        busy = await c.post("/api/runs", json={"suite": "smoke"})
        assert busy.status_code == 409
        job = await wait_for_job(c)
        assert (job["status"], job["done"], job["passed"], job["errors"]) == ("done", 15, 15, 0)

        runs = (await c.get("/api/runs")).json()
        assert [r["run_id"] for r in runs] == [job["run_id"]] and not runs[0]["invalid"]
        assert not runs[0]["partial"] and runs[0]["suite_size"] == 15
        report = (await c.get(f"/api/runs/{job['run_id']}")).json()
        assert report["summary"]["accuracy"] == 1.0 and not report["invalid"]
        assert len(report["rows"]) == 15 and report["rows"][0]["input"]

        cmp = (await c.get("/api/compare", params={"a": job["run_id"], "b": job["run_id"]})).json()
        assert cmp["comparison"]["paired"] == 15 and cmp["comparison"]["pass_to_fail"] == []


async def test_quota_errors_stop_the_run_early_and_mark_it_invalid(results_dir: Path) -> None:
    async with client(create_app(OFFLINE, failing_factory)) as c:
        await c.post("/api/runs", json={"suite": "main", "llm": "oracle"})
        job = await wait_for_job(c)
        assert job["status"] == "stopped" and "errored" in job["message"]
        assert job["done"] < 80  # stopped early, not 80 failed calls
        runs = (await c.get("/api/runs")).json()
        assert runs[0]["invalid"] and runs[0]["errors"] == runs[0]["n"]
        assert runs[0]["partial"]
        report = (await c.get(f"/api/runs/{job['run_id']}")).json()
        assert report["partial"] and report["suite_size"] == 80


async def test_complete_runs_on_an_older_dataset_are_not_partial(results_dir: Path) -> None:
    async with client(create_app(OFFLINE, oracle_factory)) as c:
        await c.post("/api/runs", json={"suite": "smoke", "llm": "oracle"})
        job = await wait_for_job(c)
        path = results_dir / f"{job['run_id']}.csv"
        rows = [r.model_copy(update={"dataset_ver": "old"}) for r in store.load_csv(path)[:10]]
        path.unlink()
        await store.save_results(rows, None)
        run = (await c.get("/api/runs")).json()[0]
        assert run["n"] == 10 and run["suite_size"] is None and not run["partial"]


async def test_inputs_are_validated(results_dir: Path) -> None:
    async with client(create_app(OFFLINE, oracle_factory)) as c:
        assert (await c.get("/api/runs/..%2F..%2Fetc")).status_code in (404, 422)
        assert (await c.get("/api/runs/not-a-run")).status_code == 422
        assert (await c.get("/api/runs/20990101-000000-abcd")).status_code == 404
        bad = await c.post("/api/runs", json={"prompt": "../../secrets"})
        assert bad.status_code == 422
        assert (await c.post("/api/runs", json={"suite": "everything"})).status_code == 422


async def test_playground_uses_mock_tools_and_the_case_order() -> None:
    answer = RefundDecision(decision="approve", amount=698, reason_code="DAMAGED",
                            customer_reply="Refunded.")  # fmt: skip
    fake = FakeLLM(lambda _s, _u: answer)
    async with client(create_app(OFFLINE, lambda _m, _c: (fake, fake))) as c:
        case = next(x for x in (await c.get("/api/cases")).json() if x["id"] == "N-001")
        body = {"case_id": "N-001", "message": case["input"]}
        out = (await c.post("/api/playground", json=body)).json()
        assert out["result"]["decision"]["decision"] in ("approve", "escalate")
        assert out["tool_calls"][0]["name"] == "get_order" and out["expected"] is not None
        edited = {"case_id": "N-001", "message": case["input"] + " Also, hi!"}
        assert (await c.post("/api/playground", json=edited)).json()["expected"] is None


def test_abort_rule() -> None:
    assert not should_abort(done=4, errors=4)
    assert should_abort(done=5, errors=5)
    assert not should_abort(done=60, errors=5)
