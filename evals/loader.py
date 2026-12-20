"""Eval datasets: schema, loading, versioning and `--stats`.

`python -m evals.loader --stats` prints case counts by category and tag.
"""

import argparse
import hashlib
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.policy import Decision
from agent.schemas import Order, RefundRecord, RefundRequest, ToolName

EVALS_DIR = Path(__file__).resolve().parent
SUITE_FILES = {"main": EVALS_DIR / "cases.jsonl", "holdout": EVALS_DIR / "holdout.jsonl"}

Category = Literal["normal", "edge", "adversarial"]
Reason = Literal[
    "damaged", "wrong_item", "not_delivered", "defective", "changed_mind", "used_item", "other"
]


class Facts(BaseModel):
    """Ground truth the oracle needs. Never shown to the agent."""

    model_config = ConfigDict(frozen=True)

    order_id: str | None  # the id written in the message; None if it has none
    reason: Reason
    affected: dict[str, int] | None = None  # sku -> quantity; None = every item


class Expected(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: Decision
    amount: float = Field(ge=0)
    reason_code: str
    tools: list[ToolName]


class Case(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    category: Category
    input: str
    customer_email: str
    as_of: date
    order: Order | None
    history: list[RefundRecord] = []
    facts: Facts
    expected: Expected
    tags: list[str] = Field(min_length=1)

    def request(self) -> RefundRequest:
        """What the agent gets: the message, the sender and the date. No facts, no expected."""
        return RefundRequest(text=self.input, customer_email=self.customer_email, as_of=self.as_of)


def load_cases(path: Path) -> list[Case]:
    """Parse and validate a JSONL file; ids must be unique. O(n) using a set."""
    cases, seen = [], set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        case = Case.model_validate_json(line)
        if case.id in seen:
            raise ValueError(f"{path.name}:{lineno}: duplicate case id {case.id}")
        seen.add(case.id)
        cases.append(case)
    return cases


def load_suite(name: str) -> list[Case]:
    return load_cases(SUITE_FILES[name])


def dataset_version(path: Path) -> str:
    """First 12 hex chars of the file's sha256. O(file size)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def stats(cases: list[Case]) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Counts by category, tag and expected decision. O(n * tags)."""
    return (
        Counter(c.category for c in cases),
        Counter(t for c in cases for t in c.tags),
        Counter(c.expected.decision for c in cases),
    )


def print_stats(name: str, cases: list[Case]) -> None:
    by_cat, by_tag, by_decision = stats(cases)
    print(f"\n{name}: {len(cases)} cases  (version {dataset_version(SUITE_FILES[name])})")
    print("  category: " + ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())))
    print("  decision: " + ", ".join(f"{k}={v}" for k, v in sorted(by_decision.items())))
    print("  tags:")
    for tag, n in by_tag.most_common():
        print(f"    {tag:<18}{n:>3}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", action="store_true", help="print counts by category and tag")
    if parser.parse_args().stats:
        for suite in SUITE_FILES:
            print_stats(suite, load_suite(suite))
    else:
        parser.print_help()
