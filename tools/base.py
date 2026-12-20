"""The interface the agent uses for the outside world. The agent never imports a client."""

from typing import Protocol

from agent.schemas import Order, RefundRecord


class Tools(Protocol):
    async def get_order(self, order_id: str) -> Order | None: ...

    async def get_refund_history(self, order_id: str) -> list[RefundRecord]: ...

    async def create_refund(self, order_id: str, amount: float) -> RefundRecord: ...
