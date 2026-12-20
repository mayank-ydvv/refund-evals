import httpx
import pytest
import respx

from tools.live import LiveTools
from tools.shopify import ShopifyClient
from tools.stripe_client import StripeClient

SHOP = "https://demo.myshopify.com/admin/api/2025-07/orders.json"
REFUNDS = "https://api.stripe.com/v1/refunds"
RAW_ORDER = {
    "order_number": 1043,
    "email": "asha@example.com",
    "note": "leave at door",
    "line_items": [{"id": 1, "sku": "MUG-01", "name": "Mug", "price": "349.00", "quantity": 2}],
    "fulfillments": [{"shipment_status": "delivered", "updated_at": "2026-11-25T10:00:00Z"}],
    "note_attributes": [{"name": "stripe_payment_intent", "value": "pi_123"}],
}


def live() -> LiveTools:
    return LiveTools(ShopifyClient("demo.myshopify.com", "t"), StripeClient("sk_test_x"))


def test_stripe_refuses_live_keys() -> None:
    with pytest.raises(ValueError, match="test-mode"):
        StripeClient("sk_live_x")


@respx.mock
async def test_order_mapping_history_and_refund() -> None:
    shop = respx.get(SHOP).mock(return_value=httpx.Response(200, json={"orders": [RAW_ORDER]}))
    respx.get(REFUNDS).mock(
        return_value=httpx.Response(200, json={"data": [{"id": "re_1", "amount": 10000}]})
    )
    create = respx.post(REFUNDS).mock(
        return_value=httpx.Response(200, json={"id": "re_2", "amount": 69800})
    )
    tools = live()
    order = await tools.get_order("1043")
    assert order is not None and order.total == 698 and str(order.delivered_on) == "2026-11-25"
    assert [r.amount for r in await tools.get_refund_history("1043")] == [100]
    assert (await tools.create_refund("1043", 698)).amount == 698
    assert shop.call_count == 1  # cached
    assert b"amount=69800" in create.calls[0].request.content
    assert create.calls[0].request.headers["idempotency-key"] == "refund-1043"


@respx.mock
async def test_missing_order_and_payment() -> None:
    respx.get(SHOP).mock(return_value=httpx.Response(200, json={"orders": []}))
    tools = live()
    assert await tools.get_order("1") is None
    assert await tools.get_refund_history("1") == []
    with pytest.raises(LookupError):
        await tools.create_refund("1", 10)


@respx.mock
async def test_undelivered_order_without_payment_ref() -> None:
    raw = RAW_ORDER | {"fulfillments": [], "note_attributes": [], "note": None}
    respx.get(SHOP).mock(return_value=httpx.Response(200, json={"orders": [raw]}))
    order = await live().get_order("1043")
    assert order is not None and order.delivered_on is None and order.payment_ref is None
