import builtins
import io
import os
from pathlib import Path

import pytest

from agent.prompts import Prompt
from evals import optimize, store
from evals.loader import load_suite
from evals.optimize import Candidate, best, pick_examples, render_example, with_section

MAIN = load_suite("main")


def test_optimizer_source_never_names_the_holdout_set() -> None:
    source = Path(optimize.__file__).read_text().lower()
    assert "holdout" not in source and "held_out" not in source
    assert optimize.TRAIN_SUITE == "main"


def test_pick_examples_failures_first_then_one_per_reason_code() -> None:
    picked = pick_examples(MAIN, {"E-020"}, k=6)
    assert picked[0].id == "E-020" and len(picked) == 6
    codes = [c.expected.reason_code for c in picked]
    assert len(set(codes)) == len(codes)
    assert all(c.order is not None for c in picked)  # only cases the LLM actually sees


def test_render_example_and_section_insert() -> None:
    text = render_example(next(c for c in MAIN if c.id == "E-020"))
    assert '"decision": "deny"' in text and "OUTSIDE_WINDOW" in text
    base = Prompt(version="v", text="Intro\n\nReturn only JSON with: x.")
    out = with_section(base, "v2", "Extra", "- be careful")
    assert out.text == "Intro\n\n## Extra\n- be careful\n\nReturn only JSON with: x."
    assert with_section(Prompt(version="v", text="no marker"), "v2", "H", "b").text.endswith(
        "## H\nb"
    )


def test_best_prefers_accuracy_then_fewer_tokens_then_base() -> None:
    p = Prompt(version="v", text="t")
    base = Candidate(name="base", prompt=p, accuracy=0.9, input_tokens=100, n=80)
    longer = Candidate(name="fewshot", prompt=p, accuracy=0.9, input_tokens=200, n=80)
    better = Candidate(name="instr", prompt=p, accuracy=0.95, input_tokens=300, n=80)
    assert best([base, longer]).name == "base"
    assert best([base, longer, better]).name == "instr"


async def test_full_loop_never_opens_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    opened: list[str] = []
    real_open, real_read = builtins.open, Path.read_text

    def guard(path: object) -> None:
        if "holdout" in os.fspath(path):  # type: ignore[arg-type]
            opened.append(os.fspath(path))  # type: ignore[arg-type]
            raise AssertionError(f"optimizer opened {path}")

    def guarded_open(file, *a, **kw):  # type: ignore[no-untyped-def]
        if isinstance(file, (str, Path)):
            guard(file)
        return real_open(file, *a, **kw)

    def guarded_read(self: Path, *a, **kw) -> str:  # type: ignore[no-untyped-def]
        guard(self)
        return real_read(self, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(Path, "read_text", guarded_read)
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(optimize, "PROMPTS_DIR", tmp_path)
    monkeypatch.setattr(optimize.Settings, "load", classmethod(lambda cls: cls()))

    code = await optimize.main(optimize.parse_args(["--llm", "oracle", "--out", "agent_test"]))
    assert code == 0 and opened == []
    written = (tmp_path / "agent_test.md").read_text()
    assert written.startswith("<!-- version: agent_test -->")
    out = capsys.readouterr().out
    assert "winner: base" in out  # oracle scores 100% everywhere: ties go to the base


def test_errored_candidates_are_disqualified_not_scored() -> None:
    p = Prompt(version="v", text="t")
    base = Candidate(name="base", prompt=p, accuracy=0.9, n=80)
    quota = Candidate(name="fewshot", prompt=p, accuracy=0.95, n=80, errors=5)  # 6.25% errors
    assert not quota.valid and best([base, quota]).name == "base"
    with pytest.raises(RuntimeError, match="API quota"):
        best([quota])
