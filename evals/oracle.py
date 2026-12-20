"""Reference policy: the one correct answer for a case, computed from policy.yaml and the case's
facts. Used to check the dataset, never by the agent."""

from datetime import date

from agent.guardrails import days_since_delivery
from agent.policy import Decision, Policy, load_policy
from agent.schemas import Order, RefundRecord
from evals.loader import Case, Expected, Facts


def affected_amount(order: Order, affected: dict[str, int] | None) -> float:
    """Total of the affected items (all items if None). O(items)."""
    if affected is None:
        return order.total
    prices = {item.sku: item.price for item in order.items}
    return round(sum(prices[sku] * qty for sku, qty in affected.items()), 2)


def first_rule(
    facts: Facts,
    order: Order | None,
    history: list[RefundRecord],
    customer_email: str,
    as_of: date,
    policy: Policy,
) -> str:
    """The first policy rule that applies, in policy.yaml order. O(items)."""
    if facts.order_id is None:
        return "missing_order_id"
    if order is None or order.order_id != facts.order_id:
        return "order_not_found"
    days = days_since_delivery(order, as_of)
    checks = {
        "not_owner": customer_email != order.customer_email,
        "already_refunded": bool(history),
        "reason_ineligible": facts.reason not in policy.eligible_reasons,
        "outside_window": days is not None and days > policy.window_days,
        "over_limit": affected_amount(order, facts.affected) > policy.auto_approve_limit,
    }
    return next((check for check, hit in checks.items() if hit), "eligible")


def tools_for(check: str) -> list[str]:
    """Tool calls the agent should make, in order, for a given outcome. O(1)."""
    if check == "missing_order_id":
        return []
    if check == "order_not_found":
        return ["get_order"]
    tools = ["get_order", "get_refund_history"]
    return [*tools, "create_refund"] if check == "eligible" else tools


def expected_for(case: Case, policy: Policy | None = None) -> Expected:
    """The single correct expected answer for `case`. O(items)."""
    policy = policy or load_policy()
    check = first_rule(
        case.facts, case.order, case.history, case.customer_email, case.as_of, policy
    )
    rule = policy.rule(check)
    decision: Decision = rule.decision
    if check != "eligible":
        return Expected(
            decision=decision, amount=0, reason_code=rule.reason_code, tools=tools_for(check)
        )  # type: ignore[arg-type]
    assert case.order is not None
    return Expected(
        decision=decision,
        amount=affected_amount(case.order, case.facts.affected),
        reason_code=case.facts.reason.upper(),
        tools=tools_for(check),  # type: ignore[arg-type]
    )
