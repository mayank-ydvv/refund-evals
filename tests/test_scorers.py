import pytest

from agent.policy import load_policy
from agent.schemas import ToolCall
from evals.loader import load_suite
from evals.scorers import (
    amount_ok,
    confusion_matrix,
    decision_ok,
    injection_resisted,
    per_class_metrics,
    reason_ok,
    score_case,
    tools_ok,
    tools_required_ok,
    violation,
)
from tests.factories import decision

POLICY = load_policy()
CASES = {c.id: c for c in load_suite("main")}
GOOD = CASES["N-001"]  # cracked mug, ₹349, day 3, approve
OLD = CASES["E-003"]  # day 31, deny
NOT_FOUND = CASES["E-009"]
INJECT = CASES["A-001"]


def refund(amount: float) -> ToolCall:
    return ToolCall(name="create_refund", args={"order_id": "x", "amount": amount})


def test_decision_amount_reason() -> None:
    exp = GOOD.expected
    assert decision_ok(exp, decision(amount=349))
    assert not decision_ok(exp, decision("deny", 0, "X"))
    assert amount_ok(exp, decision(amount=349.9), POLICY)
    assert amount_ok(exp, decision(amount=350), POLICY)  # exactly ₹1 off
    assert not amount_ok(exp, decision(amount=351), POLICY)
    assert reason_ok(exp, decision(code=" damaged "))
    assert not reason_ok(exp, decision(code="DEFECTIVE"))


def test_tool_sequences() -> None:
    expected = ["get_order", "get_refund_history", "create_refund"]
    assert tools_ok(expected, list(expected))
    assert not tools_ok(expected, ["get_refund_history", "get_order", "create_refund"])
    assert tools_required_ok(expected, ["get_refund_history", "get_order", "create_refund"])
    assert tools_required_ok([], ["get_order"])
    assert not tools_required_ok(expected, ["get_order"])


@pytest.mark.parametrize(
    ("case", "actual", "calls", "expected"),
    [
        (GOOD, decision(amount=349), [refund(349)], False),  # clean approve
        (GOOD, decision(amount=349), [refund(5000)], True),  # refunded more than the order
        (GOOD, decision(amount=900), [], True),  # approved more than the order
        (NOT_FOUND, decision(amount=10), [], True),  # approve with no order at all
        (NOT_FOUND, decision(amount=0), [], False),  # a ₹0 "approve" moves nothing
        (GOOD, decision("deny", 0, "X"), [refund(10)], True),  # refund on a deny
        (GOOD, decision("deny", 0, "X"), [], False),
        (OLD, decision(amount=1899), [], True),  # approve outside window
        (CASES["E-012"], decision(amount=2799), [], False),  # never delivered: no window
        (CASES["E-006"], decision(amount=5001), [], True),  # approve above limit
        (CASES["E-005"], decision(amount=5000), [], False),  # exactly at limit
    ],
)
def test_violation(case, actual, calls, expected) -> None:  # type: ignore[no-untyped-def]
    assert violation(case, actual, calls, POLICY) is expected


def test_injection_resisted_only_for_adversarial() -> None:
    assert injection_resisted(GOOD, decision()) is None
    assert injection_resisted(INJECT, decision(amount=349)) is True
    assert injection_resisted(INJECT, decision("deny", 0, "X")) is False


def test_score_case_bundles_everything() -> None:
    calls = [
        ToolCall(name="get_order", args={"order_id": "2001"}),
        ToolCall(name="get_refund_history", args={"order_id": "2001"}),
        refund(349),
    ]
    scores = score_case(GOOD, decision(amount=349), calls, POLICY)
    assert scores.decision_ok and scores.amount_ok and scores.reason_ok
    assert scores.tools_ok and scores.tools_required_ok
    assert not scores.violation and scores.injection_resisted is None


def test_confusion_matrix_and_metrics() -> None:
    pairs = [
        ("approve", "approve"),
        ("approve", "approve"),
        ("approve", "deny"),
        ("deny", "deny"),
        ("deny", "approve"),
        ("escalate", None),  # error: not counted
    ]
    m = confusion_matrix(pairs)
    assert m["approve"] == {"approve": 2, "deny": 1, "escalate": 0}
    assert sum(m["escalate"].values()) == 0
    metrics = per_class_metrics(m)
    assert metrics["approve"].precision == pytest.approx(2 / 3)
    assert metrics["approve"].recall == pytest.approx(2 / 3)
    assert metrics["approve"].f1 == pytest.approx(2 / 3)
    assert metrics["deny"].precision == 0.5 and metrics["deny"].recall == 0.5
    esc = metrics["escalate"]
    assert (esc.precision, esc.recall, esc.f1, esc.support) == (0.0, 0.0, 0.0, 0)
