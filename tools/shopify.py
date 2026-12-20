"""Minimal Shopify Admin REST client: look up one order by its order number."""

from datetime import date
from typing import Any

import httpx

from agent.schemas import Order, OrderItem

API_VERSION = "2025-07"
TIMEOUT_S = 10.0


def delivered_on(raw: dict[str, Any]) -> date | None:
    """Date of the first fulfillment marked delivered, if any. O(fulfillments)."""
    for f in raw.get("fulfillments") or []:
        if f.get("shipment_status") == "delivered" and f.get("updated_at"):
            return date.fromisoformat(f["updated_at"][:10])
    return None


def to_order(raw: dict[str, Any]) -> Order:
    """Map a Shopify order JSON to our Order. O(line items)."""
    items = tuple(
        OrderItem(
            sku=li.get("sku") or str(li["id"]),
            name=li["name"],
            price=float(li["price"]),
            quantity=li["quantity"],
        )
        for li in raw["line_items"]
    )
    return Order(
        order_id=str(raw["order_number"]),
        customer_email=raw.get("email") or "",
        items=items,
        delivered_on=delivered_on(raw),
        notes=raw.get("note") or "",
        payment_ref=payment_ref(raw),
    )


def payment_ref(raw: dict[str, Any]) -> str | None:
    """Stripe payment intent id, stored on the order as note attribute
    `stripe_payment_intent`. O(attributes)."""
    attrs = raw.get("note_attributes") or []
    return next((a["value"] for a in attrs if a.get("name") == "stripe_payment_intent"), None)


class ShopifyClient:
    def __init__(self, shop: str, token: str, http: httpx.AsyncClient | None = None):
        self._base = f"https://{shop}/admin/api/{API_VERSION}"
        self._http = http or httpx.AsyncClient(timeout=TIMEOUT_S)
        self._headers = {"X-Shopify-Access-Token": token}

    async def get_order(self, order_id: str) -> Order | None:
        """One GET by order name (#1043). O(1) requests."""
        resp = await self._http.get(
            f"{self._base}/orders.json",
            params={"name": f"#{order_id}", "status": "any"},
            headers=self._headers,
        )
        resp.raise_for_status()
        orders = resp.json()["orders"]
        return to_order(orders[0]) if orders else None
