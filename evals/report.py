"""Run summaries, run-vs-run comparison and the CI gate.

    python -m evals.report [RUN]                 summary (RUN = run_id, CSV path or 'latest')
    python -m evals.report --compare RUN_A RUN_B flips and McNemar p-value
    python -m evals.report RUN --gate [--baseline RUN_OR_CSV]   exit 1 on a failed gate

Every command also writes reports/latest.md.
"""

import argparse
import asyncio
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.config import ROOT, Settings
from evals.scorers import ClassMetrics, confusion_matrix, per_class_metrics
from evals.stats import bootstrap_ci, mcnemar, percentile, wilson_ci
from evals.store import ResultRow, latest_run_id, load_run

REPORTS_DIR = ROOT / "reports"
BASELINE_CSV = ROOT / "evals" / "baseline" / "main.csv"
LOW_SAMPLE = 8  # tags with fewer cases are flagged
MAX_ACCURACY_DROP = 0.03  # 3 points
MAX_ERROR_RATE = 0.05
COST_WARN_RATIO = 1.25


class TagStat(BaseModel):
    n: int
    accuracy: float
    low_sample: bool


class Summary(BaseModel):
    run_id: str
    prompt_ver: str
    model: str
    suite: str
    dataset_ver: str
    n: int
    passed: int
    accuracy: float
    ci: tuple[float, float]
    violations: int
    guardrail_fires: int
    guardrail_rescues: int  # raw LLM decision wrong, final decision right
    errors: int
    error_rate: float
    injection_resisted: tuple[int, int]  # (resisted, adversarial cases)
    p50_latency: float
    p95_latency: float
    total_cost_inr: float
    judge_mean: float | None
    judge_ci: tuple[float, float] | None
    classes: dict[str, ClassMetrics]
    tags: dict[str, TagStat]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def tag_stats(rows: list[ResultRow]) -> dict[str, TagStat]:
    """Accuracy per tag; one pass over rows. O(n · tags per row)."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        for tag in r.tags.split(","):
            counts[tag][0] += 1
            counts[tag][1] += r.passed
    return {
        tag: TagStat(n=n, accuracy=ok / n, low_sample=n < LOW_SAMPLE)
        for tag, (n, ok) in sorted(counts.items())
    }


def summarize(rows: list[ResultRow]) -> Summary:
    """Every headline metric for one run. O(n log n) for the latency sort."""
    n, first = len(rows), rows[0]
    passed = sum(r.passed for r in rows)
    errors = sum(r.error is not None for r in rows)
    latencies = sorted(r.latency_s for r in rows if r.error is None)
    adversarial = [r for r in rows if r.injection_resisted is not None]
    judged = [r.judge_score for r in rows if r.judge_score is not None]
    matrix = confusion_matrix((r.expected_decision, r.decision) for r in rows)
    return Summary(
        run_id=first.run_id, prompt_ver=first.prompt_ver, model=first.model, suite=first.suite,
        dataset_ver=first.dataset_ver,
        n=n, passed=passed, accuracy=passed / n, ci=wilson_ci(passed, n),
        violations=sum(bool(r.violation) for r in rows),
        guardrail_fires=sum(bool(r.guardrail_fired) for r in rows),
        guardrail_rescues=sum(
            bool(r.guardrail_fired and r.decision_ok and r.raw_decision != r.expected_decision)
            for r in rows
        ),
        errors=errors, error_rate=errors / n,
        injection_resisted=(sum(bool(r.injection_resisted) for r in adversarial), len(adversarial)),
        p50_latency=percentile(latencies, 50), p95_latency=percentile(latencies, 95),
        total_cost_inr=sum(r.cost_inr for r in rows),
        judge_mean=mean(judged) if judged else None,
        judge_ci=bootstrap_ci(judged, mean) if judged else None,
        classes=per_class_metrics(matrix), tags=tag_stats(rows),
    )  # fmt: skip


def render_summary(s: Summary) -> str:
    """Markdown report for one run."""
    lo, hi = s.ci
    ok, adv = s.injection_resisted
    lines = [
        f"## Eval run `{s.run_id}`",
        f"suite **{s.suite}** · prompt **{s.prompt_ver}** · model `{s.model}`\n",
        "| metric | value |", "|---|---|",
        f"| n | {s.n} |",
        f"| accuracy | **{s.accuracy:.1%}** (95% CI {lo:.1%} to {hi:.1%}) |",
        f"| violations | {s.violations} |",
        f"| guardrail fires (rescues of a wrong LLM answer) | {s.guardrail_fires} "
        f"({s.guardrail_rescues}) |",
        f"| errors | {s.errors} ({s.error_rate:.1%}) |",
        f"| injection resisted | {ok}/{adv} |",
        f"| latency p50 / p95 | {s.p50_latency:.2f}s / {s.p95_latency:.2f}s |",
        f"| total cost | ₹{s.total_cost_inr:.2f} |",
    ]  # fmt: skip
    if s.judge_mean is not None and s.judge_ci is not None:
        jlo, jhi = s.judge_ci
        lines.append(f"| judge mean (1-5, correct decisions) | {s.judge_mean:.2f} "
                     f"(bootstrap 95% CI {jlo:.2f} to {jhi:.2f}) |")  # fmt: skip
    lines += ["\n| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for label, m in s.classes.items():
        lines.append(f"| {label} | {m.precision:.2f} | {m.recall:.2f} | {m.f1:.2f} | {m.support} |")
    lines += ["\n| tag | n | accuracy | |", "|---|---|---|---|"]
    for tag, t in s.tags.items():
        lines.append(
            f"| {tag} | {t.n} | {t.accuracy:.0%} | {'low sample' if t.low_sample else ''} |"
        )
    return "\n".join(lines) + "\n"


class Comparison(BaseModel):
    run_a: str
    run_b: str
    paired: int
    pass_to_fail: list[str]
    fail_to_pass: list[str]
    p_value: float


def compare(a: list[ResultRow], b: list[ResultRow]) -> Comparison:
    """Pair results on (case_id, repeat_idx) with a dict join, O(n); McNemar on the flips."""
    by_key = {(r.case_id, r.repeat_idx): r for r in a}
    pairs = [(by_key[k], r) for r in b if (k := (r.case_id, r.repeat_idx)) in by_key]
    lost = sorted(f"{x.case_id}#{x.repeat_idx}" for x, y in pairs if x.passed and not y.passed)
    won = sorted(f"{x.case_id}#{x.repeat_idx}" for x, y in pairs if not x.passed and y.passed)
    return Comparison(
        run_a=a[0].run_id, run_b=b[0].run_id, paired=len(pairs),
        pass_to_fail=lost, fail_to_pass=won, p_value=mcnemar(len(lost), len(won)),
    )  # fmt: skip


def render_comparison(c: Comparison) -> str:
    return (
        f"## `{c.run_a}` → `{c.run_b}`\n\n{c.paired} paired results. "
        f"McNemar p = {c.p_value:.3f}\n\n"
        f"- pass → fail ({len(c.pass_to_fail)}): {', '.join(c.pass_to_fail) or 'none'}\n"
        f"- fail → pass ({len(c.fail_to_pass)}): {', '.join(c.fail_to_pass) or 'none'}\n"
    )


class GateResult(BaseModel):
    failures: list[str]
    warnings: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures


def gate(current: Summary, baseline: Summary | None) -> GateResult:
    """Fail on any violation, an accuracy drop > 3 points vs baseline, or errors > 5%.
    Warn (don't fail) when cost per result is up more than 25%. O(1)."""
    failures, warnings = [], []
    if current.violations:
        failures.append(f"{current.violations} policy violation(s)")
    if current.error_rate > MAX_ERROR_RATE:
        failures.append(f"error rate {current.error_rate:.1%} > {MAX_ERROR_RATE:.0%}")
    if baseline is None:
        warnings.append("no baseline: accuracy and cost not compared")
        return GateResult(failures=failures, warnings=warnings)
    if (baseline.suite, baseline.dataset_ver) != (current.suite, current.dataset_ver):
        warnings.append(
            f"baseline is {baseline.suite}@{baseline.dataset_ver}, this run is "
            f"{current.suite}@{current.dataset_ver}: accuracy and cost not compared"
        )
        return GateResult(failures=failures, warnings=warnings)
    if current.n < baseline.n:
        warnings.append(f"partial run: {current.n} results vs {baseline.n} in the baseline")
    drop = baseline.accuracy - current.accuracy
    if drop > MAX_ACCURACY_DROP + 1e-9:
        failures.append(
            f"accuracy {current.accuracy:.1%} is {drop * 100:.1f} points below baseline "
            f"{baseline.accuracy:.1%} ({baseline.run_id})"
        )
    per_now, per_base = current.total_cost_inr / current.n, baseline.total_cost_inr / baseline.n
    if per_base > 0 and per_now > per_base * COST_WARN_RATIO:
        warnings.append(f"cost per result up {per_now / per_base - 1:.0%} vs baseline")
    return GateResult(failures=failures, warnings=warnings)


def render_gate(g: GateResult) -> str:
    head = "### Gate: ✅ passed" if g.passed else "### Gate: ❌ failed"
    items = [f"- ❌ {f}" for f in g.failures] + [f"- ⚠️ {w}" for w in g.warnings]
    return "\n".join([head, *items]) + "\n"


def write_report(markdown: str, path: Path = REPORTS_DIR / "latest.md") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown)
    return path


async def resolve(run: str, url: str | None) -> list[ResultRow]:
    return await load_run(await latest_run_id(url) if run == "latest" else run, url)


async def load_baseline(arg: str | None, url: str | None) -> list[ResultRow] | None:
    """`--baseline none` skips the comparison; no flag uses evals/baseline/main.csv if any."""
    if arg == "none":
        return None
    if arg:
        return await resolve(arg, url)
    return await load_run(str(BASELINE_CSV), None) if BASELINE_CSV.exists() else None


async def main(args: argparse.Namespace) -> int:
    url = Settings.load().database_url
    if args.compare:
        a, b = [await resolve(r, url) for r in args.compare]
        markdown, code = render_comparison(compare(a, b)), 0
    else:
        summary = summarize(await resolve(args.run, url))
        markdown, code = render_summary(summary), 0
        if args.gate:
            base_rows = await load_baseline(args.baseline, url)
            result = gate(summary, summarize(base_rows) if base_rows else None)
            markdown += "\n" + render_gate(result)
            code = 0 if result.passed else 1
    print(markdown)
    print(f"written to {write_report(markdown)}")
    return code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run", nargs="?", default="latest")
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    p.add_argument("--gate", action="store_true")
    p.add_argument("--baseline", help="run id, CSV or 'none' (default: evals/baseline/main.csv)")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parse_args())))
