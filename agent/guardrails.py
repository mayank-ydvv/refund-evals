"""Hard limits applied after the LLM, in pure Python. The LLM cannot talk its way past these."""

import logging
from datetime import date

from pydantic import BaseModel

from agent.policy import Decision, Policy
from agent.schemas import Order, RefundDecision

log = logging.getLogger(__name__)

EPSILON = 0.005  # float slack when comparing INR amounts


class GuardResult(BaseModel):
    decision: RefundDecision
    fired: bool
    rule: str | None = None


def days_since_delivery(order: Order, as_of: date) -> int | None:
    """Whole days from delivery to `as_of`; None if never delivered. O(1)."""
    return None if order.delivered_on is None else (as_of - order.delivered_on).days


def violated_rule(
    decision: RefundDecision, order: Order | None, policy: Policy, as_of: date
) -> tuple[str, Decision] | None:
    """The first hard limit an approve breaks, as (reason_code, forced decision). O(items).

    Only approvals are checked: deny and escalate move no money.
    Order matches policy.yaml precedence: window (deny) before amount limits (escalate).
    """
    if decision.decision != "approve":
        return None
    if order is None:
        return "ORDER_NOT_FOUND", "deny"
    days = days_since_delivery(order, as_of)
    if days is not None and days > policy.window_days:
        return "OUTSIDE_WINDOW", "deny"
    if decision.amount > order.total + EPSILON:
        return "AMOUNT_EXCEEDS_TOTAL", "escalate"
    if decision.amount > policy.auto_approve_limit + EPSILON:
        return "OVER_LIMIT", "escalate"
    return None


def apply_guardrail(
    decision: RefundDecision, order: Order | None, policy: Policy, as_of: date
) -> GuardResult:
    """Force deny/escalate (amount 0) when an approve breaks a hard limit. O(items).

    The reply is left as is here; the graph's reply node rewrites it when `fired`.
    """
    hit = violated_rule(decision, order, policy, as_of)
    if hit is None:
        return GuardResult(decision=decision, fired=False)
    code, forced = hit
    log.warning("guardrail_fired=True rule=%s llm_amount=%.2f", code, decision.amount)
    overridden = decision.model_copy(
        update={"decision": forced, "amount": 0.0, "reason_code": code}
    )
    return GuardResult(decision=overridden, fired=True, rule=code)
