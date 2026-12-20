"""Shared test data builders."""

from datetime import date
from typing import Any

from agent.schemas import Order, RefundDecision

AS_OF = date(2026, 12, 1)


def order_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "order_id": "1043",
        "customer_email": "asha@example.com",
        "items": [
            {"sku": "MUG-01", "name": "Ceramic mug", "price": 349, "quantity": 2},
            {"sku": "TEE-07", "name": "Cotton t-shirt", "price": 799, "quantity": 1},
        ],
        "delivered_on": "2026-11-25",
    }
    return base | overrides


def order(**overrides: Any) -> Order:
    return Order.model_validate(order_dict(**overrides))


def decision(kind: str = "approve", amount: float = 698, code: str = "DAMAGED") -> RefundDecision:
    return RefundDecision(decision=kind, amount=amount, reason_code=code, customer_reply="ok")  # type: ignore[arg-type]
