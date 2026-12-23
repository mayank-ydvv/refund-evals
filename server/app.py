"""Local web app over the eval system: start runs, read reports, compare runs, try the agent.

    uv run uvicorn server.app:app --host 127.0.0.1 --port 8100     (or: make web)

Every endpoint calls the same functions as the command-line tools. Bind to 127.0.0.1 only:
there is no login, and a run spends the API key's quota.
"""

import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.config import Settings
from agent.graph import Agent
from agent.llm import LLMError, RateLimiter, make_llm
from agent.policy import load_policy
from agent.prompts import PROMPTS_DIR
from evals.harness import make_llms, select_cases
from evals.loader import Case, dataset_version, load_suite
from evals.report import MAX_ERROR_RATE, compare, gate, load_baseline, summarize
from evals.store import ResultRow, list_runs, load_run
from server.jobs import BusyError, JobRunner, LLMFactory, RunRequest
from tools.mocks import MockTools

SUITES = ("smoke", "main", "holdout")
ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web" / "dist"
RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")


class PlaygroundRequest(BaseModel):
    case_id: str
    message: str
    customer_email: str | None = None
    prompt: str = "agent_v1"


def has_key(settings: Settings) -> bool:
    return bool(settings.llm_api_key.get_secret_value())


def prompt_names() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.md"))


def all_cases() -> dict[str, Case]:
    """Every case of main and holdout by id. O(n)."""
    return {c.id: c for suite in ("main", "holdout") for c in load_suite(suite)}


def suite_sizes() -> dict[tuple[str, str], int]:
    """Cases per (suite, dataset version), for the current dataset only: an older version's
    size is unknown, so its runs are never called partial. O(n)."""
    picked = {suite: select_cases(suite) for suite in SUITES}
    return {(s, dataset_version(path)): len(cases) for s, (cases, path) in picked.items()}


def check_prompt(name: str) -> None:
    if name not in prompt_names():
        raise HTTPException(422, f"unknown prompt {name!r}")


def check_run_id(run_id: str) -> None:
    if not RUN_ID_RE.match(run_id):  # load_run also accepts paths: never pass user text through
        raise HTTPException(422, "bad run id")


def real_llm_factory(settings: Settings) -> LLMFactory:
    """Real LLMs share one rate limiter for the whole process: runs and playground alike."""
    limiter = RateLimiter(settings.llm_rpm)

    def factory(mode: str, cases: list[Case]) -> tuple[Any, Any]:
        if mode == "oracle":
            return make_llms("oracle", cases, settings)
        if not has_key(settings):
            raise HTTPException(400, "LLM_API_KEY is not set in .env: use the oracle mode")
        return (make_llm(settings, settings.agent_model, limiter),
                make_llm(settings, settings.judge_model, limiter))  # fmt: skip

    return factory


def row_view(r: ResultRow, cases: dict[str, Case]) -> dict[str, Any]:
    case = cases.get(r.case_id)
    exp = case.expected if case else None
    return {
        "case_id": r.case_id, "repeat": r.repeat_idx, "category": r.category, "tags": r.tags,
        "input": case.input if case else None, "passed": r.passed, "error": r.error,
        "expected": exp.model_dump() if exp else {"decision": r.expected_decision},
        "decision": r.decision, "raw_decision": r.raw_decision, "amount": r.amount,
        "reason_code": r.reason_code, "guardrail_rule": r.guardrail_rule,
        "reply": r.customer_reply, "judge_score": r.judge_score, "latency_s": r.latency_s,
    }  # fmt: skip


async def load_rows(run_id: str, url: str | None) -> list[ResultRow]:
    check_run_id(run_id)
    try:
        return await load_run(run_id, url)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


async def run_report(run_id: str, url: str | None) -> dict[str, Any]:
    rows = await load_rows(run_id, url)
    summary = summarize(rows)
    baseline = await load_baseline(None, None)
    verdict = gate(summary, summarize(baseline) if baseline else None)
    cases = all_cases()
    size = suite_sizes().get((summary.suite, summary.dataset_ver))
    return {
        "summary": summary.model_dump(),
        "invalid": summary.error_rate > MAX_ERROR_RATE,
        "suite_size": size, "partial": size is not None and summary.n < size,
        "gate": {"passed": verdict.passed, "failures": verdict.failures,
                 "warnings": verdict.warnings},
        "rows": [row_view(r, cases) for r in sorted(rows, key=lambda r: (r.passed, r.case_id))],
    }  # fmt: skip


def add_run_routes(app: FastAPI, settings: Settings, runner: JobRunner) -> None:
    @app.get("/api/options")
    def options() -> dict[str, Any]:
        return {
            "suites": list(SUITES), "prompts": prompt_names(),
            "has_api_key": has_key(settings),
            "agent_model": settings.agent_model, "judge_model": settings.judge_model,
        }  # fmt: skip

    @app.get("/api/runs")
    async def runs() -> list[dict[str, Any]]:
        listed = await list_runs(settings.database_url)
        sizes = suite_sizes()
        return [
            {**r.model_dump(), "invalid": r.errors / r.n > MAX_ERROR_RATE,
             "suite_size": (size := sizes.get((r.suite, r.dataset_ver))),
             "partial": size is not None and r.n < size}
            for r in listed
        ]  # fmt: skip

    @app.get("/api/runs/{run_id}")
    async def report(run_id: str) -> dict[str, Any]:
        return await run_report(run_id, settings.database_url)

    @app.post("/api/runs", status_code=202)
    async def start(req: RunRequest) -> dict[str, Any]:
        check_prompt(req.prompt)
        try:
            return runner.start(req).model_dump()
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/job")
    def job() -> dict[str, Any] | None:
        return runner.current.model_dump() if runner.current else None

    @app.post("/api/job/stop")
    def stop() -> dict[str, bool]:
        return {"stopped": runner.stop()}


def add_compare_route(app: FastAPI, settings: Settings) -> None:
    @app.get("/api/compare")
    async def compare_runs(a: str, b: str) -> dict[str, Any]:
        rows_a = await load_rows(a, settings.database_url)
        rows_b = await load_rows(b, settings.database_url)
        sa, sb = summarize(rows_a), summarize(rows_b)
        inputs = {c.id: c.input for c in all_cases().values()}
        result = compare(rows_a, rows_b)
        flipped = [k.split("#")[0] for k in result.pass_to_fail + result.fail_to_pass]
        return {
            "a": sa.model_dump(), "b": sb.model_dump(), "comparison": result.model_dump(),
            "invalid": max(sa.error_rate, sb.error_rate) > MAX_ERROR_RATE,
            "inputs": {cid: inputs.get(cid) for cid in flipped},
        }  # fmt: skip


def add_playground_routes(app: FastAPI, factory: LLMFactory) -> None:
    @app.get("/api/cases")
    def cases() -> list[dict[str, Any]]:
        return [
            {"id": c.id, "category": c.category, "input": c.input, "email": c.customer_email,
             "tags": c.tags, "has_order": c.order is not None}
            for c in all_cases().values()
        ]  # fmt: skip

    @app.post("/api/playground")
    async def playground(req: PlaygroundRequest) -> dict[str, Any]:
        """One request on mock tools (never live Shopify/Stripe), with the case's order."""
        check_prompt(req.prompt)
        case = all_cases().get(req.case_id)
        if case is None:
            raise HTTPException(404, f"unknown case {req.case_id!r}")
        agent_llm, _ = factory("real", [case])
        agent = Agent(agent_llm, prompt=req.prompt, policy=load_policy())
        tools = MockTools(case.order, case.history)
        request = case.request().model_copy(
            update={
                "text": req.message,
                "customer_email": req.customer_email or case.customer_email,
            }
        )
        try:
            result = await agent.run(request, tools)
        except LLMError as exc:
            raise HTTPException(503, f"model call failed: {str(exc)[:300]}") from exc
        same = req.message == case.input and request.customer_email == case.customer_email
        return {
            "result": result.model_dump(), "tool_calls": [c.model_dump() for c in tools.calls],
            "order": case.order.model_dump() if case.order else None,
            "expected": case.expected.model_dump() if same else None,
        }  # fmt: skip


def add_spa(app: FastAPI) -> None:
    """Serve the built web app; every non-API path gets index.html (hash routes)."""
    if DIST.exists():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(404, "no such API route")
            return FileResponse(DIST / "index.html")


def create_app(settings: Settings | None = None, llm_factory: LLMFactory | None = None) -> FastAPI:
    settings = settings or Settings.load()
    factory = llm_factory or real_llm_factory(settings)
    runner = JobRunner(settings, factory)
    app = FastAPI(title="refund-evals")
    app.state.runner = runner

    add_run_routes(app, settings, runner)
    add_compare_route(app, settings)
    add_playground_routes(app, factory)
    add_spa(app)
    return app


app = create_app()
