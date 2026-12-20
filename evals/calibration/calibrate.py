"""Judge-vs-human agreement.

    python -m evals.calibration.calibrate --template RUN   write labeling_template.csv (40 rows)
    python -m evals.calibration.calibrate --from-csv FILE  filled template -> human_labels.jsonl
    python -m evals.calibration.calibrate [--labels FILE]  agreement report

Reports exact agreement, agreement within ±1 and Cohen's kappa on pass/fail (score >= 4),
then prints every disagreement.
"""

import argparse
import asyncio
import csv
import random
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from agent.config import Settings
from evals.loader import load_suite
from evals.store import ResultRow, load_run

CAL_DIR = Path(__file__).resolve().parent
LABELS = CAL_DIR / "human_labels.jsonl"
SAMPLE_LABELS = CAL_DIR / "human_labels.sample.jsonl"
TEMPLATE = CAL_DIR / "labeling_template.csv"
PASS_SCORE = 4
TEMPLATE_SIZE = 40
TEMPLATE_COLUMNS = ["run_id", "case_id", "repeat_idx", "input", "decision", "amount",
                    "customer_reply", "human_score", "notes"]  # fmt: skip


class Label(BaseModel):
    run_id: str
    case_id: str
    repeat_idx: int = 0
    human_score: int = Field(ge=1, le=5)
    judge_score: int | None = Field(default=None, ge=1, le=5)  # else looked up from the run
    notes: str = ""


class Agreement(BaseModel):
    n: int
    exact: float
    within_one: float
    kappa: float


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two raters' binary labels. O(n).

    kappa = (po - pe) / (1 - pe); when pe = 1 (both raters constant) it is 1 if they agree.
    """
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two equal-length, non-empty label lists")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def agreement(pairs: list[tuple[int, int]]) -> Agreement:
    """(human, judge) score pairs -> agreement stats. O(n)."""
    n = len(pairs)
    return Agreement(
        n=n,
        exact=sum(h == j for h, j in pairs) / n,
        within_one=sum(abs(h - j) <= 1 for h, j in pairs) / n,
        kappa=cohen_kappa([h >= PASS_SCORE for h, _ in pairs], [j >= PASS_SCORE for _, j in pairs]),
    )


def read_labels(path: Path) -> list[Label]:
    return [Label.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]


async def attach_judge_scores(labels: list[Label], url: str | None) -> list[Label]:
    """Fill missing judge scores from the labelled runs; one load per run. O(n)."""
    runs: dict[str, dict[tuple[str, int], ResultRow]] = {}
    out = []
    for label in labels:
        if label.judge_score is None:
            if label.run_id not in runs:
                rows = await load_run(label.run_id, url)
                runs[label.run_id] = {(r.case_id, r.repeat_idx): r for r in rows}
            row = runs[label.run_id].get((label.case_id, label.repeat_idx))
            if row is None or row.judge_score is None:
                raise LookupError(f"no judge score for {label.case_id} in run {label.run_id}")
            label = label.model_copy(update={"judge_score": row.judge_score})
        out.append(label)
    return out


def render(stats: Agreement, labels: list[Label]) -> str:
    lines = [
        f"{stats.n} labelled replies",
        f"exact agreement     {stats.exact:.1%}",
        f"within ±1           {stats.within_one:.1%}",
        f"Cohen's kappa (pass = score >= {PASS_SCORE}): {stats.kappa:.3f}",
        "\nDisagreements (human vs judge):",
    ]
    for lb in labels:
        if lb.human_score != lb.judge_score:
            assert lb.judge_score is not None
            flip = " PASS/FAIL FLIP" if (lb.human_score >= PASS_SCORE) != (
                lb.judge_score >= PASS_SCORE) else ""  # fmt: skip
            lines.append(f"  {lb.case_id}#{lb.repeat_idx}: human {lb.human_score} vs judge "
                         f"{lb.judge_score}{flip}  {lb.notes}".rstrip())  # fmt: skip
    return "\n".join(lines)


def write_template(
    rows: list[ResultRow], path: Path | None = None, size: int = TEMPLATE_SIZE
) -> int:
    """Seeded sample of judged rows for a human to score 1-5. Judge scores are left out so
    they can't bias the labeller. O(n)."""
    judged = [r for r in rows if r.judge_score is not None and r.customer_reply]
    sample = random.Random(0).sample(judged, min(size, len(judged)))
    inputs = {c.id: c.input for suite in ("main", "holdout") for c in load_suite(suite)}
    with (path or TEMPLATE).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        for r in sorted(sample, key=lambda r: (r.case_id, r.repeat_idx)):
            writer.writerow({
                "run_id": r.run_id, "case_id": r.case_id, "repeat_idx": r.repeat_idx,
                "input": inputs.get(r.case_id, ""), "decision": r.decision, "amount": r.amount,
                "customer_reply": r.customer_reply, "human_score": "", "notes": "",
            })  # fmt: skip
    return len(sample)


def csv_to_labels(src: Path, dest: Path | None = None) -> int:
    """Filled template -> human_labels.jsonl; rows without a score are skipped. O(n)."""
    with src.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human_score"].strip()]
    labels = [Label(run_id=r["run_id"], case_id=r["case_id"], repeat_idx=int(r["repeat_idx"]),
                    human_score=int(r["human_score"]), notes=r["notes"]) for r in rows]  # fmt: skip
    (dest or LABELS).write_text(
        "".join(lb.model_dump_json(exclude_none=True) + "\n" for lb in labels)
    )
    return len(labels)


async def main(args: argparse.Namespace) -> int:
    url = Settings.load().database_url
    if args.template:
        n = write_template(await load_run(args.template, url))
        print(f"wrote {n} rows to {TEMPLATE}: fill human_score (1-5), then run --from-csv")
        return 0
    if args.from_csv:
        print(f"wrote {csv_to_labels(Path(args.from_csv))} labels to {LABELS}")
        return 0
    path = Path(args.labels) if args.labels else LABELS
    if not path.exists():
        print(f"{path} not found. Make a template with --template RUN, "
              f"or try --labels {SAMPLE_LABELS}")  # fmt: skip
        return 1
    labels = await attach_judge_scores(read_labels(path), url)
    pairs = [(lb.human_score, lb.judge_score or 0) for lb in labels]
    print(render(agreement(pairs), labels))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--labels", help=f"labels JSONL (default {LABELS.name})")
    p.add_argument("--template", metavar="RUN", help="write a labeling template from a judged run")
    p.add_argument("--from-csv", metavar="FILE", help="convert a filled template to JSONL")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parse_args())))
