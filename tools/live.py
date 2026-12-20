"""`Tools` over the real clients: Shopify for orders, Stripe (test mode) for refunds."""

from agent.schemas import Order, RefundRecord
from tools.shopify import ShopifyClient
from tools.stripe_client import StripeClient


class LiveTools:
    def __init__(self, shopify: ShopifyClient, stripe: StripeClient):
        self._shopify = shopify
        self._stripe = stripe
        self._orders: dict[str, Order | None] = {}

    async def get_order(self, order_id: str) -> Order | None:
        """Cached per instance so later steps don't refetch. O(1) after the first call."""
        if order_id not in self._orders:
            self._orders[order_id] = await self._shopify.get_order(order_id)
        return self._orders[order_id]

    async def _payment_ref(self, order_id: str) -> str | None:
        order = await self.get_order(order_id)
        return order.payment_ref if order else None

    async def get_refund_history(self, order_id: str) -> list[RefundRecord]:
        ref = await self._payment_ref(order_id)
        return await self._stripe.list_refunds(ref) if ref else []

    async def create_refund(self, order_id: str, amount: float) -> RefundRecord:
        ref = await self._payment_ref(order_id)
        if ref is None:
            raise LookupError(f"order {order_id} has no payment to refund")
        return await self._stripe.create_refund(ref, amount, key=f"refund-{order_id}")
