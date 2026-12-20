"""Typed view of policy.yaml, shared by the agent, guardrail, oracle and scorers."""

from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"

Decision = Literal["approve", "deny", "escalate"]


class Rule(BaseModel):
    model_config = ConfigDict(frozen=True)

    check: str
    decision: Decision
    reason_code: str
    text: str


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True)

    currency: str
    window_days: int = Field(gt=0)
    auto_approve_limit: float = Field(gt=0)
    eligible_reasons: tuple[str, ...]
    ineligible_reasons: tuple[str, ...]
    amount_tolerance: float = Field(ge=0)
    rules: tuple[Rule, ...]

    def rule(self, check: str) -> Rule:
        """The rule for `check`. O(r), r = number of rules (8)."""
        return next(r for r in self.rules if r.check == check)


@cache
def load_policy(path: Path = POLICY_PATH) -> Policy:
    """Parse and validate policy.yaml once per path. O(file size)."""
    return Policy.model_validate(yaml.safe_load(path.read_text()))


def policy_text(path: Path = POLICY_PATH) -> str:
    """The raw YAML, as injected into the agent prompt."""
    return path.read_text()
