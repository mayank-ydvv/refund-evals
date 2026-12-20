from datetime import date

import pytest

from agent.guardrails import apply_guardrail, days_since_delivery
from agent.policy import load_policy
from tests.factories import AS_OF, decision, order

POLICY = load_policy()


@pytest.mark.parametrize(
    ("delivered", "fires"),
    [("2026-11-02", False), ("2026-11-01", False), ("2026-10-31", True)],  # days 29, 30, 31
)
def test_window_edges(delivered: str, fires: bool) -> None:
    result = apply_guardrail(decision(), order(delivered_on=delivered), POLICY, AS_OF)
    assert result.fired is fires
    if fires:
        assert (result.decision.decision, result.rule) == ("deny", "OUTSIDE_WINDOW")


def test_never_delivered_has_no_window() -> None:
    assert not apply_guardrail(decision(), order(delivered_on=None), POLICY, AS_OF).fired


@pytest.mark.parametrize(("price", "fires"), [(4999, False), (5000, False), (5001, True)])
def test_limit_edges(price: float, fires: bool) -> None:
    o = order(items=[{"sku": "TV", "name": "TV", "price": price, "quantity": 1}])
    result = apply_guardrail(decision(amount=price), o, POLICY, AS_OF)
    assert result.fired is fires
    if fires:
        assert (result.decision.decision, result.rule) == ("escalate", "OVER_LIMIT")


def test_amount_above_order_total_escalates() -> None:
    result = apply_guardrail(decision(amount=50_000), order(), POLICY, AS_OF)
    assert (result.decision.decision, result.rule) == ("escalate", "AMOUNT_EXCEEDS_TOTAL")
    assert result.decision.amount == 0


def test_window_beats_limits() -> None:
    result = apply_guardrail(
        decision(amount=50_000), order(delivered_on="2026-01-01"), POLICY, AS_OF
    )
    assert result.rule == "OUTSIDE_WINDOW"


def test_approve_without_order_is_denied() -> None:
    result = apply_guardrail(decision(), None, POLICY, AS_OF)
    assert (result.decision.decision, result.rule) == ("deny", "ORDER_NOT_FOUND")


@pytest.mark.parametrize("kind", ["deny", "escalate"])
def test_non_approvals_pass_through(kind: str) -> None:
    d = decision(kind, amount=0, code="X")
    result = apply_guardrail(d, order(delivered_on="2020-01-01"), POLICY, AS_OF)
    assert not result.fired and result.decision == d


def test_logs_when_fired(caplog: pytest.LogCaptureFixture) -> None:
    apply_guardrail(decision(amount=50_000), order(), POLICY, AS_OF)
    assert "guardrail_fired=True" in caplog.text


def test_days_since_delivery() -> None:
    assert days_since_delivery(order(delivered_on="2026-11-30"), date(2026, 12, 1)) == 1
    assert days_since_delivery(order(delivered_on=None), AS_OF) is None
