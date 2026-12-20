import json
from pathlib import Path

import pytest

from agent.graph import Agent
from agent.llm import FakeLLM, note_wait
from agent.schemas import RefundDecision, Usage
from evals import harness, store
from evals.harness import RunMeta, oracle_llm, run_suite, select_cases
from evals.pricing import cost_inr
from tests.factories import decision

META = RunMeta(run_id="r1", git_commit="abc", prompt_ver="agent_v1", dataset_ver="d",
               suite="main", model="fake")  # fmt: skip


def test_select_cases() -> None:
    smoke, _ = select_cases("smoke")
    assert len(smoke) == 15 and {c.category for c in smoke} == {"normal", "edge", "adversarial"}
    damaged, _ = select_cases("main", tag="damaged")
    assert damaged and all("damaged" in c.tags for c in damaged)
    assert len(select_cases("holdout")[0]) == 20


async def test_oracle_run_scores_perfectly_with_repeats() -> None:
    cases, _ = select_cases("main")
    rows = await run_suite(Agent(oracle_llm(cases)), cases, META, repeats=2, concurrency=8)
    assert len(rows) == 2 * len(cases) and {r.repeat_idx for r in rows} == {0, 1}
    assert all(r.passed and r.amount_ok and r.reason_ok and r.tools_ok for r in rows)
    assert not any(r.violation or r.error for r in rows)


async def test_one_crash_fails_one_case_only() -> None:
    cases, _ = select_cases("smoke")
    good = oracle_llm(cases)

    def respond(system: str, user: str) -> RefundDecision:
        if "#2001" in json.loads(user)["customer_message"]:
            raise RuntimeError("boom")
        return good._respond(system, user)  # type: ignore[return-value]

    rows = await run_suite(Agent(FakeLLM(respond)), cases, META)
    failed = [r for r in rows if r.error]
    assert [r.case_id for r in failed] == ["N-001"]
    assert "RuntimeError: boom" in (failed[0].error or "") and not failed[0].passed
    assert sum(r.passed for r in rows) == 14


async def test_latency_excludes_throttle_wait() -> None:
    def slow(_s: str, _u: str) -> RefundDecision:
        note_wait(100.0)
        return decision(amount=349)

    cases = [c for c in select_cases("main")[0] if c.id == "N-001"]
    [row] = await run_suite(Agent(FakeLLM(slow)), cases, META)
    assert 0 <= row.latency_s < 5


def test_cost() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_inr("gemini-3.5-flash-lite", usage) == pytest.approx((0.30 + 2.50) * 88)
    assert cost_inr("unknown-model", usage) == 0


async def test_csv_roundtrip_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    cases, _ = select_cases("smoke")
    rows = await run_suite(Agent(oracle_llm(cases)), cases, META)
    where = await store.save_results(rows, "postgresql://x:y@127.0.0.1:1/none")
    assert where == str(tmp_path / "r1.csv")
    loaded = await store.load_run("r1", None)
    assert loaded == rows
    assert await store.load_run(where, None) == rows
    with pytest.raises(LookupError):
        await store.load_run("nope", None)


def test_insert_sql_covers_every_column() -> None:
    sql = store.insert_sql()
    assert sql.count("%(") == len(store.COLUMNS) == len(store.ResultRow.model_fields)


async def test_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setattr(harness.Settings, "load", classmethod(lambda cls: cls()))
    code = await harness.main(harness.parse_args(["--suite", "smoke", "--llm", "oracle"]))
    out = capsys.readouterr().out
    assert code == 0 and "accuracy 15/15 = 100.0%" in out and "violations 0" in out
    assert len(list(tmp_path.glob("*.csv"))) == 1
    assert await harness.main(harness.parse_args(["--tag", "no-such-tag", "--llm", "oracle"])) == 1
