import csv
from pathlib import Path

import pytest

from agent.graph import Agent
from agent.llm import FakeLLM
from agent.schemas import RefundDecision
from evals import store
from evals.calibration import calibrate
from evals.calibration.calibrate import Label, agreement, cohen_kappa
from evals.harness import RunMeta, judge_row, oracle_llm, run_suite, select_cases
from evals.judge import Judge, JudgeCache, JudgeScore, cache_key, judge_input, load_judge_prompt
from tests.factories import decision

META = RunMeta(run_id="j1", git_commit="a", prompt_ver="agent_v1", dataset_ver="d",
               suite="smoke", model="fake")  # fmt: skip


def score(c: int = 5, t: int = 4, cl: int = 4) -> JudgeScore:
    return JudgeScore(correctness=c, tone=t, clarity=cl, rationale="r")


def test_cohen_kappa_hand_example() -> None:
    # 10 replies; human P P P P P P F F F F, judge P P P P P F P F F F
    # po = 8/10 = 0.8; both rate 60% pass -> pe = .6*.6 + .4*.4 = 0.52
    # kappa = (0.8 - 0.52) / (1 - 0.52) = 0.28 / 0.48 = 0.58333
    human = [True] * 6 + [False] * 4
    judge = [True] * 5 + [False, True] + [False] * 3
    assert cohen_kappa(human, judge) == pytest.approx(0.58333, abs=1e-5)
    assert cohen_kappa([True, False], [True, False]) == 1.0
    assert cohen_kappa([True, True], [True, True]) == 1.0  # pe = 1, full agreement
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_agreement() -> None:
    stats = agreement([(5, 5), (4, 5), (2, 4), (3, 3)])
    assert (stats.n, stats.exact, stats.within_one) == (4, 0.5, 0.75)


def test_overall_rounds_half_up() -> None:
    assert (
        score(5, 4, 4).overall == 4 and score(5, 5, 4).overall == 5 and score(1, 1, 2).overall == 1
    )


def test_judge_prompt_has_three_graded_examples() -> None:
    prompt = load_judge_prompt()
    assert prompt.version == "judge_v1" and prompt.text.count("Example ") == 3
    bad = Path("/tmp") / "no_version_judge.md"
    bad.write_text("x")
    with pytest.raises(ValueError):
        load_judge_prompt(bad)


async def test_judge_caches_by_prompt_input_and_reply(tmp_path: Path) -> None:
    llm = FakeLLM(lambda _s, _u: score())
    judge = Judge(llm, JudgeCache(tmp_path / "c.sqlite"))
    d = decision(amount=349)
    first = await judge.score("msg", d)
    again = await Judge(llm, JudgeCache(tmp_path / "c.sqlite")).score("msg", d)  # new process
    assert first == again and len(llm.prompts) == 1 and judge.calls == 1
    await judge.score("msg", d.model_copy(update={"customer_reply": "other"}))
    assert len(llm.prompts) == 2
    assert cache_key("v1", "a", "b") != cache_key("v2", "a", "b")
    assert cache_key("v1", "a", "b", "m1") != cache_key("v1", "a", "b", "m2")
    assert '"reply": "ok"' in judge_input("msg", d)


async def test_harness_judges_only_correct_decisions(tmp_path: Path) -> None:
    cases, _ = select_cases("smoke")
    judge = Judge(FakeLLM(lambda _s, _u: score(4, 4, 4)), JudgeCache(tmp_path / "c.sqlite"))
    rows = await run_suite(Agent(oracle_llm(cases)), cases, META, judge=judge)
    assert all(r.judge_score == 4 for r in rows) and judge.calls == 15
    wrong = rows[0].model_copy(update={"decision_ok": False, "judge_score": None})
    assert (await judge_row(wrong, cases[0], None, judge)).judge_score is None  # type: ignore[arg-type]


async def test_judge_failure_does_not_fail_case(tmp_path: Path) -> None:
    def boom(_s: str, _u: str) -> RefundDecision:
        raise RuntimeError("judge down")

    cases, _ = select_cases("smoke")
    judge = Judge(FakeLLM(boom), JudgeCache(tmp_path / "c.sqlite"))
    rows = await run_suite(Agent(oracle_llm(cases)), cases, META, judge=judge)
    assert all(r.passed and r.judge_score is None for r in rows)
    assert "judge down" in (rows[0].judge_detail or "")


async def test_template_csv_labels_and_calibrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(calibrate, "TEMPLATE", tmp_path / "template.csv")
    monkeypatch.setattr(calibrate, "LABELS", tmp_path / "labels.jsonl")
    monkeypatch.setattr(calibrate.Settings, "load", classmethod(lambda cls: cls()))
    cases, _ = select_cases("smoke")
    judge = Judge(FakeLLM(lambda _s, _u: score(4, 4, 4)), JudgeCache(tmp_path / "c.sqlite"))
    rows = await run_suite(Agent(oracle_llm(cases)), cases, META, judge=judge)
    store.save_csv(rows, tmp_path / "j1.csv")

    assert await calibrate.main(calibrate.parse_args(["--labels", str(tmp_path / "x")])) == 1
    assert await calibrate.main(calibrate.parse_args(["--template", "j1"])) == 0
    with (tmp_path / "template.csv").open() as f:
        filled = list(csv.DictReader(f))
    assert len(filled) == 15 and "judge_score" not in filled[0]  # labeller can't see the judge
    for i, row in enumerate(filled):
        row["human_score"] = "" if i == 0 else ("2" if i == 1 else "4")
    with (tmp_path / "filled.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(filled[0]))
        writer.writeheader()
        writer.writerows(filled)
    assert (
        await calibrate.main(calibrate.parse_args(["--from-csv", str(tmp_path / "filled.csv")]))
        == 0
    )
    assert await calibrate.main(calibrate.parse_args([])) == 0
    out = capsys.readouterr().out
    assert "14 labelled replies" in out and "PASS/FAIL FLIP" in out


async def test_missing_judge_score_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    cases, _ = select_cases("smoke")
    store.save_csv(await run_suite(Agent(oracle_llm(cases)), cases, META), tmp_path / "j1.csv")
    with pytest.raises(LookupError):
        await calibrate.attach_judge_scores(
            [Label(run_id="j1", case_id="N-001", human_score=4)], None
        )


async def test_sample_labels_run(capsys: pytest.CaptureFixture[str]) -> None:
    code = await calibrate.main(calibrate.parse_args(["--labels", str(calibrate.SAMPLE_LABELS)]))
    assert code == 0 and "40 labelled replies" in capsys.readouterr().out
