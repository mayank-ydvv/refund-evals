from pathlib import Path

import pytest

from agent.graph import Agent
from evals import report, store
from evals.harness import RunMeta, oracle_llm, run_suite, select_cases
from evals.report import compare, gate, render_comparison, render_summary, summarize
from evals.store import ResultRow

N = len(select_cases("main")[0])


async def oracle_rows(run_id: str = "base") -> list[ResultRow]:
    cases, _ = select_cases("main")
    meta = RunMeta(run_id=run_id, git_commit="a", prompt_ver="agent_v1", dataset_ver="d",
                   suite="main", model="gemini-3.5-flash-lite")  # fmt: skip
    return await run_suite(Agent(oracle_llm(cases)), cases, meta)


def break_rows(rows: list[ResultRow], n: int, run_id: str, **fields: object) -> list[ResultRow]:
    """Copy of rows where the first n are wrong decisions (plus any extra fields)."""
    out = []
    for i, r in enumerate(rows):
        update: dict[str, object] = {"run_id": run_id}
        if i < n:
            update |= {"decision_ok": False, "decision": "approve", **fields}
        out.append(r.model_copy(update=update))
    return out


async def test_summary_of_perfect_run() -> None:
    s = summarize(await oracle_rows())
    assert (s.n, s.passed, s.accuracy, s.violations, s.errors) == (N, N, 1.0, 0, 0)
    assert s.ci[1] == pytest.approx(1.0) and s.ci[0] > 0.9
    assert s.injection_resisted == (15, 15)
    assert s.classes["approve"].f1 == 1.0
    assert (
        s.tags["damaged"].n == sum("damaged" in c.tags for c in select_cases("main")[0])
        and not s.tags["damaged"].low_sample
    )
    assert s.tags["fake_admin"].low_sample
    md = render_summary(s)
    assert "accuracy | **100.0%**" in md and "low sample" in md


async def test_summary_counts_errors_and_rescues() -> None:
    rows = await oracle_rows()
    rows[0] = rows[0].model_copy(update={"error": "boom", "decision": None, "decision_ok": None})
    rows[1] = rows[1].model_copy(update={"guardrail_fired": True, "raw_decision": "approve"})
    s = summarize(rows)
    assert (s.errors, s.passed, s.guardrail_fires) == (1, N - 1, 1)
    assert s.guardrail_rescues == (rows[1].expected_decision != "approve")


async def test_compare_lists_flips_with_mcnemar() -> None:
    a = await oracle_rows("a")
    b = break_rows(a, 7, "b")
    b[10] = b[10].model_copy(update={"run_id": "b"})
    a[10] = a[10].model_copy(update={"decision_ok": False})  # failed in a, passes in b
    c = compare(a, b)
    assert (c.paired, len(c.pass_to_fail), len(c.fail_to_pass)) == (N, 7, 1)
    assert len(c.fail_to_pass) == 1
    assert c.p_value == pytest.approx(0.0703, abs=1e-3)  # exact: b=7, c=1
    assert "pass → fail (7)" in render_comparison(c)


async def test_gate_rules() -> None:
    base = summarize(await oracle_rows())
    assert gate(base, base).passed
    dropped = summarize(break_rows(await oracle_rows("x"), 3, "x"))  # -3.75 points
    assert not gate(dropped, base).passed
    small = summarize(break_rows(await oracle_rows("y"), 2, "y"))  # -2.5 points
    assert gate(small, base).passed
    violating = summarize(break_rows(await oracle_rows("v"), 1, "v", violation=True))
    assert any("violation" in f for f in gate(violating, base).failures)
    errs = await oracle_rows("e")
    errs = [
        r.model_copy(update={"error": "x"}) if i < 5 else r for i, r in enumerate(errs)
    ]  # 6.25%
    assert any("error rate" in f for f in gate(summarize(errs), base).failures)
    pricey = [r.model_copy(update={"cost_inr": 1.0}) for r in await oracle_rows("p")]
    cheap = summarize([r.model_copy(update={"cost_inr": 0.5}) for r in await oracle_rows()])
    result = gate(summarize(pricey), cheap)
    assert result.passed and any("cost" in w for w in result.warnings)
    assert any("no baseline" in w for w in gate(base, None).warnings)
    part = gate(summarize((await oracle_rows("h"))[:12]), base)
    assert part.passed and any("partial run: 12" in w for w in part.warnings)
    other = base.model_copy(update={"suite": "smoke", "accuracy": 0.5})
    mismatch = gate(other, base)
    assert mismatch.passed and any("not compared" in w for w in mismatch.warnings)


async def test_cli_gate_exits_1_on_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(report, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(report, "BASELINE_CSV", tmp_path / "none.csv")
    monkeypatch.setattr(report.Settings, "load", classmethod(lambda cls: cls()))
    monkeypatch.setattr(report, "write_report", lambda md: Path(tmp_path / "latest.md"))
    good = await oracle_rows("good")
    store.save_csv(good, tmp_path / "good.csv")
    store.save_csv(break_rows(good, 10, "bad"), tmp_path / "bad.csv")
    assert await report.main(report.parse_args(["good", "--gate", "--baseline", "good"])) == 0
    assert await report.main(report.parse_args(["bad", "--gate", "--baseline", "good"])) == 1
    assert "Gate: ❌ failed" in capsys.readouterr().out
    assert await report.main(report.parse_args(["latest"])) == 0
    assert await report.main(report.parse_args(["--compare", "good", "bad"])) == 0
    assert await report.main(report.parse_args(["good", "--gate"])) == 0  # no baseline: warn
    assert await report.main(report.parse_args(["bad", "--gate", "--baseline", "none"])) == 0


def test_write_report(tmp_path: Path) -> None:
    path = report.write_report("# hi", tmp_path / "r" / "latest.md")
    assert path.read_text() == "# hi"
