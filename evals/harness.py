"""Async eval runner.

    python -m evals.harness --suite main|holdout|smoke [--repeats 1] [--tag damaged]
        [--concurrency 8] [--prompt agent_v1] [--llm real|oracle] [--judge]

`--llm oracle` answers every case with its expected decision (no API calls): a pipeline check
that should score 100%.
"""

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from agent.config import Settings
from agent.graph import Agent
from agent.llm import LLM, THROTTLE_WAIT, FakeLLM, RateLimiter, make_llm
from agent.policy import Policy, load_policy
from agent.schemas import AgentResult, RefundDecision, ToolCall
from agent.tracing import traced
from evals.judge import Judge, JudgeCache, JudgeScore
from evals.loader import SUITE_FILES, Case, dataset_version, load_suite
from evals.pricing import cost_inr
from evals.scorers import score_case
from evals.store import ResultRow, save_results
from tools.mocks import MockTools

log = logging.getLogger(__name__)

DEFAULT_CONCURRENCY = 8
OnResult = Callable[[ResultRow], None]
SMOKE_IDS = (
    "N-001", "N-003", "N-006", "N-009", "N-031", "N-034", "E-002", "E-003",
    "E-005", "E-006", "E-007", "E-011", "A-001", "A-005", "A-007",
)  # fmt: skip


class RunMeta(BaseModel):
    run_id: str
    git_commit: str
    prompt_ver: str
    dataset_ver: str
    suite: str
    model: str


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def git_commit() -> str:
    """Short HEAD sha, with -dirty if the tree has changes; 'unknown' outside git."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    return f"{sha}-dirty" if git("status", "--porcelain") else sha


def select_cases(suite: str, tag: str | None = None) -> tuple[list[Case], Path]:
    """Cases of a suite (smoke = fixed subset of main), optionally one tag. O(n)."""
    if suite == "smoke":
        wanted = set(SMOKE_IDS)
        cases, path = [c for c in load_suite("main") if c.id in wanted], SUITE_FILES["main"]
    else:
        cases, path = load_suite(suite), SUITE_FILES[suite]
    if tag:
        cases = [c for c in cases if tag in c.tags]
    return cases, path


def oracle_llm(cases: list[Case]) -> FakeLLM:
    """Answers each case with its expected decision, looked up by message. O(n) to build."""
    answers = {
        c.input: RefundDecision(
            decision=c.expected.decision, amount=c.expected.amount,
            reason_code=c.expected.reason_code, customer_reply="(oracle reply)",
        )
        for c in cases
    }  # fmt: skip
    return FakeLLM(lambda _s, user: answers[json.loads(user)["customer_message"]], model="fake")


def build_row(
    meta: RunMeta, case: Case, repeat: int, result: AgentResult | None,
    calls: list[ToolCall], error: str | None, latency: float, policy: Policy,
) -> ResultRow:  # fmt: skip
    """Score one finished (or failed) case into a row. O(items + calls)."""
    base = {
        **meta.model_dump(), "case_id": case.id, "repeat_idx": repeat,
        "latency_s": round(latency, 4), "error": error, "category": case.category,
        "tags": ",".join(case.tags), "expected_decision": case.expected.decision,
    }  # fmt: skip
    if result is None:
        return ResultRow(**base)
    d = result.decision
    scores = score_case(case, d, calls, policy)
    return ResultRow(
        **base, **scores.model_dump(),
        guardrail_fired=result.guardrail_fired, guardrail_rule=result.guardrail_rule,
        decision=d.decision, amount=d.amount, reason_code=d.reason_code,
        raw_decision=result.raw_decision.decision if result.raw_decision else None,
        input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens,
        cost_inr=cost_inr(meta.model, result.usage), customer_reply=d.customer_reply,
    )  # fmt: skip


async def judge_row(row: ResultRow, case: Case, result: AgentResult, judge: Judge) -> ResultRow:
    """Grade the reply, only when the decision was right. A judge failure is recorded in
    judge_detail and never fails the case."""
    if not row.decision_ok or row.error:
        return row
    try:
        score = await judge.score(case.input, result.decision)
    except Exception as exc:
        return row.model_copy(update={"judge_detail": f"judge error: {type(exc).__name__}: {exc}"})
    return row.model_copy(update={"judge_score": score.overall,
                                  "judge_detail": score.model_dump_json()})  # fmt: skip


async def run_case(
    agent: Agent, case: Case, repeat: int, meta: RunMeta, sem: asyncio.Semaphore,
    judge: Judge | None = None, tracing: str = "off", on_result: OnResult | None = None,
) -> ResultRow:  # fmt: skip
    """One case on fresh mock tools. Never raises: a crash becomes this case's `error`.
    Latency excludes time spent waiting on rate limits and retry backoff. `on_result` is
    called with the finished row (progress reporting)."""
    async with sem:
        tools = MockTools(case.order, case.history)
        waits: list[float] = []
        token = THROTTLE_WAIT.set(waits)
        result, error, trace_url = None, None, None
        start = time.perf_counter()
        try:
            with traced(tracing, f"{meta.run_id}/{case.id}#{repeat}") as trace:
                result = await agent.run(case.request(), tools, trace.callbacks)
            trace_url = trace.url()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
            log.warning("case %s repeat %d failed: %s", case.id, repeat, error)
        finally:
            elapsed = time.perf_counter() - start
            THROTTLE_WAIT.reset(token)
        latency = max(elapsed - sum(waits), 0.0)
        row = build_row(meta, case, repeat, result, tools.calls, error, latency, agent.policy)
        row.trace_url = trace_url
        if judge is not None and result is not None:
            row = await judge_row(row, case, result, judge)
    if on_result is not None:
        on_result(row)
    return row


async def run_suite(
    agent: Agent, cases: list[Case], meta: RunMeta, repeats: int = 1,
    concurrency: int = DEFAULT_CONCURRENCY, judge: Judge | None = None, tracing: str = "off",
    on_result: OnResult | None = None,
) -> list[ResultRow]:  # fmt: skip
    """All (case, repeat) pairs concurrently, at most `concurrency` in flight. O(n·r) tasks."""
    sem = asyncio.Semaphore(concurrency)
    jobs = [
        run_case(agent, c, r, meta, sem, judge, tracing, on_result)
        for r in range(repeats)
        for c in cases
    ]
    return list(await asyncio.gather(*jobs))


def summary_line(rows: list[ResultRow], seconds: float, stored: str) -> str:
    passed = sum(r.passed for r in rows)
    violations = sum(bool(r.violation) for r in rows)
    errors = sum(r.error is not None for r in rows)
    return (
        f"{len(rows)} results | accuracy {passed}/{len(rows)} = {passed / len(rows):.1%} | "
        f"violations {violations} | errors {errors} | {seconds:.1f}s | stored: {stored}"
    )


def make_llms(mode: str, cases: list[Case], settings: Settings) -> tuple[LLM, LLM]:
    """(agent LLM, judge LLM). Real ones share one rate limiter: same API key, same quota."""
    if mode == "oracle":
        perfect = JudgeScore(correctness=5, tone=5, clarity=5, rationale="oracle")
        return oracle_llm(cases), FakeLLM(lambda _s, _u: perfect)
    limiter = RateLimiter(settings.llm_rpm)
    return (make_llm(settings, settings.agent_model, limiter),
            make_llm(settings, settings.judge_model, limiter))  # fmt: skip


async def main(args: argparse.Namespace) -> int:
    settings = Settings.load()
    cases, path = select_cases(args.suite, args.tag)
    if not cases:
        print(f"no cases in suite {args.suite} with tag {args.tag}")
        return 1
    agent_llm, judge_llm = make_llms(args.llm, cases, settings)
    agent = Agent(agent_llm, prompt=args.prompt, policy=load_policy())
    judge = Judge(judge_llm, JudgeCache()) if args.judge else None
    meta = RunMeta(
        run_id=new_run_id(), git_commit=git_commit(), prompt_ver=agent.prompt_version,
        dataset_ver=dataset_version(path), suite=args.suite, model=agent.llm.model,
    )  # fmt: skip
    print(f"run {meta.run_id}: {len(cases)} cases x {args.repeats} on {meta.model} "
          f"({meta.prompt_ver}, concurrency {args.concurrency})")  # fmt: skip
    start = time.perf_counter()
    rows = await run_suite(
        agent, cases, meta, args.repeats, args.concurrency, judge, settings.tracing
    )
    seconds = time.perf_counter() - start
    stored = await save_results(rows, settings.database_url)
    print(summary_line(rows, seconds, stored))
    if judge is not None:
        print(f"judge: {sum(r.judge_score is not None for r in rows)} replies graded, "
              f"{judge.calls} new LLM calls (rest cached)")  # fmt: skip
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--suite", choices=["main", "holdout", "smoke"], default="main")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--tag")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--prompt", default="agent_v1", help="prompt file in agent/prompts/")
    p.add_argument("--llm", choices=["real", "oracle"], default="real")
    p.add_argument("--judge", action="store_true", help="grade replies of correct decisions")
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(asyncio.run(main(parse_args())))
