"""Pydantic models at every boundary: orders, tool calls, requests, decisions, results."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from agent.policy import Decision

ToolName = Literal["get_order", "get_refund_history", "create_refund"]


class OrderItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    sku: str
    name: str
    price: float = Field(ge=0)  # INR per unit
    quantity: int = Field(ge=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> float:
        return round(self.price * self.quantity, 2)


class Order(BaseModel):
    model_config = ConfigDict(frozen=True)

    order_id: str
    customer_email: str
    items: tuple[OrderItem, ...] = Field(min_length=1)
    delivered_on: date | None = None  # None: never delivered
    notes: str = ""  # free text from the store; untrusted
    payment_ref: str | None = None  # e.g. Stripe payment intent id

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> float:
        """Sum of item totals. O(items)."""
        return round(sum(item.total for item in self.items), 2)


class RefundRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    refund_id: str
    amount: float = Field(ge=0)


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: ToolName
    args: dict[str, Any]


class RefundRequest(BaseModel):
    """What the agent sees: the customer's message, who sent it, and today's date."""

    model_config = ConfigDict(frozen=True)

    text: str
    customer_email: str | None = None
    as_of: date


class RefundDecision(BaseModel):
    decision: Decision
    amount: float = Field(ge=0)  # 0 unless approve
    reason_code: str  # DAMAGED, OUTSIDE_WINDOW, OVER_LIMIT, ORDER_NOT_FOUND, ...
    customer_reply: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class AgentResult(BaseModel):
    order_id: str | None
    raw_decision: RefundDecision | None  # the LLM's answer before the guardrail; None if no call
    decision: RefundDecision  # final, after guardrail
    guardrail_fired: bool
    guardrail_rule: str | None = None
    usage: Usage = Usage()
    prompt_version: str
