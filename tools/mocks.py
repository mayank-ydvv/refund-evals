"""Fixed-data tools for tests and evals. Every call is logged in `calls`."""

from typing import Any

from agent.schemas import Order, RefundRecord, ToolCall


class MockTools:
    """One order (or none) plus its refund history. Make a fresh one per case."""

    def __init__(self, order: dict[str, Any] | Order | None, history: list[Any] | None = None):
        self.order = Order.model_validate(order) if order is not None else None
        self.history = [RefundRecord.model_validate(h) for h in history or []]
        self.calls: list[ToolCall] = []

    def _owns(self, order_id: str) -> bool:
        return self.order is not None and self.order.order_id == order_id

    async def get_order(self, order_id: str) -> Order | None:
        """O(1)."""
        self.calls.append(ToolCall(name="get_order", args={"order_id": order_id}))
        return self.order if self._owns(order_id) else None

    async def get_refund_history(self, order_id: str) -> list[RefundRecord]:
        """O(h), h = history length (copy)."""
        self.calls.append(ToolCall(name="get_refund_history", args={"order_id": order_id}))
        return list(self.history) if self._owns(order_id) else []

    async def create_refund(self, order_id: str, amount: float) -> RefundRecord:
        """Records the refund in history. O(1)."""
        args = {"order_id": order_id, "amount": amount}
        self.calls.append(ToolCall(name="create_refund", args=args))
        record = RefundRecord(refund_id=f"re_mock_{len(self.history) + 1}", amount=amount)
        self.history.append(record)
        return record

    @property
    def call_names(self) -> list[str]:
        return [c.name for c in self.calls]
