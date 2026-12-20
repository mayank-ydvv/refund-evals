"""Runs only when Postgres from docker-compose is up (`docker compose up -d`)."""

import os
import uuid

import psycopg
import pytest

from agent.graph import Agent
from evals import store
from evals.harness import RunMeta, oracle_llm, run_suite, select_cases

URL = os.environ.get("TEST_DATABASE_URL", "postgresql://evals:evals@localhost:5433/evals")


def reachable() -> bool:
    try:
        psycopg.connect(URL, connect_timeout=1).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not reachable(), reason="Postgres not running")


async def test_batch_insert_and_load() -> None:
    run_id = f"test-{uuid.uuid4().hex[:8]}"
    meta = RunMeta(run_id=run_id, git_commit="abc", prompt_ver="agent_v1", dataset_ver="d",
                   suite="smoke", model="fake")  # fmt: skip
    cases, _ = select_cases("smoke")
    rows = await run_suite(Agent(oracle_llm(cases)), cases, meta)
    assert await store.save_results(rows, URL) == "postgres:eval_results"
    loaded = await store.load_run(run_id, URL)
    assert sorted(loaded, key=lambda r: r.case_id) == sorted(rows, key=lambda r: r.case_id)
    async with await psycopg.AsyncConnection.connect(URL) as conn:
        await conn.execute("DELETE FROM eval_results WHERE run_id = %s", (run_id,))
        await conn.commit()
