"""Eval runs started from the web app: one at a time, in the background, with live progress.

The runner calls the same `run_suite` / `save_results` as `python -m evals.harness`.
A run stops early when errors pile up (almost always the API quota), so a dead key doesn't
burn half an hour of retries; the rows finished so far are still saved.
"""

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel

from agent.config import Settings
from agent.graph import Agent
from agent.llm import LLM
from agent.policy import load_policy
from evals.harness import RunMeta, git_commit, new_run_id, run_suite, select_cases
from evals.judge import Judge, JudgeCache
from evals.loader import Case, dataset_version
from evals.store import ResultRow, save_results

log = logging.getLogger(__name__)

ABORT_MIN_ERRORS = 5
ABORT_ERROR_SHARE = 0.2  # stop once ≥5 results errored and they are ≥20% of those done

LLMFactory = Callable[[str, list[Case]], tuple[LLM, LLM]]  # (mode, cases) -> (agent, judge)


class RunRequest(BaseModel):
    suite: Literal["smoke", "main", "holdout"] = "smoke"
    prompt: str = "agent_v1"
    llm: Literal["real", "oracle"] = "oracle"
    judge: bool = False
    tag: str | None = None


class JobState(BaseModel):
    run_id: str
    request: RunRequest
    status: Literal["running", "done", "stopped", "failed"] = "running"
    total: int
    done: int = 0
    passed: int = 0
    errors: int = 0
    started_at: datetime
    finished_at: datetime | None = None
    message: str = ""


class BusyError(Exception):
    """A run is already in progress."""


def should_abort(done: int, errors: int) -> bool:
    return errors >= ABORT_MIN_ERRORS and errors / done >= ABORT_ERROR_SHARE


class JobRunner:
    def __init__(self, settings: Settings, llm_factory: LLMFactory):
        self.settings = settings
        self.llm_factory = llm_factory
        self.current: JobState | None = None
        self._task: asyncio.Task[None] | None = None
        self._rows: list[ResultRow] = []
        self._stop_reason = ""

    @property
    def busy(self) -> bool:
        return self.current is not None and self.current.status == "running"

    def start(self, req: RunRequest) -> JobState:
        """Validate, then launch the run as a task. O(n) to pick the cases."""
        if self.busy:
            raise BusyError(f"run {self.current.run_id} is still going")  # type: ignore[union-attr]
        cases, path = select_cases(req.suite, req.tag)
        if not cases:
            raise ValueError(f"no cases in {req.suite} with tag {req.tag!r}")
        agent_llm, judge_llm = self.llm_factory(req.llm, cases)
        agent = Agent(agent_llm, prompt=req.prompt, policy=load_policy())
        judge = Judge(judge_llm, JudgeCache()) if req.judge else None
        meta = RunMeta(
            run_id=new_run_id(), git_commit=git_commit(), prompt_ver=agent.prompt_version,
            dataset_ver=dataset_version(path), suite=req.suite, model=agent_llm.model,
        )  # fmt: skip
        self.current = JobState(
            run_id=meta.run_id, request=req, total=len(cases), started_at=datetime.now(UTC)
        )
        self._rows, self._stop_reason = [], ""
        self._task = asyncio.create_task(self._run(agent, cases, meta, judge))
        return self.current

    def stop(self, reason: str = "stopped by user") -> bool:
        if not self.busy or self._task is None:
            return False
        self._stop_reason = reason
        self._task.cancel()
        return True

    def _on_result(self, row: ResultRow) -> None:
        state = self.current
        assert state is not None
        self._rows.append(row)
        state.done += 1
        state.passed += row.passed
        state.errors += row.error is not None
        if row.error and row.error.startswith("QuotaExhausted"):
            self.stop(f"stopped: {row.error.split(': ', 1)[-1]}")
        elif should_abort(state.done, state.errors):
            self.stop(f"stopped: {state.errors} of {state.done} results errored "
                      f"(last: {row.error or ''}"[:300] + ")")  # fmt: skip

    async def _run(
        self, agent: Agent, cases: list[Case], meta: RunMeta, judge: Judge | None
    ) -> None:
        state = self.current
        assert state is not None
        try:
            await run_suite(agent, cases, meta, judge=judge, on_result=self._on_result)
            state.status = "done"
        except asyncio.CancelledError:
            state.status, state.message = "stopped", self._stop_reason
        except Exception as exc:  # a crash outside run_case (it catches per-case errors)
            log.exception("run %s crashed", meta.run_id)
            state.status, state.message = "failed", f"{type(exc).__name__}: {exc}"[:300]
        if self._rows:
            stored = await save_results(self._rows, self.settings.database_url)
            state.message = f"{state.message} · saved {len(self._rows)} results to {stored}".strip(
                " ·"
            )
        state.finished_at = datetime.now(UTC)
