"""Minimal Stripe refunds client. Test mode only: live keys are refused."""

import httpx

from agent.schemas import RefundRecord

BASE_URL = "https://api.stripe.com/v1"
TIMEOUT_S = 10.0


def to_paise(amount: float) -> int:
    return round(amount * 100)


class StripeClient:
    def __init__(self, secret_key: str, http: httpx.AsyncClient | None = None):
        if not secret_key.startswith("sk_test_"):
            raise ValueError("StripeClient only accepts test-mode keys (sk_test_...)")
        self._http = http or httpx.AsyncClient(timeout=TIMEOUT_S)
        self._auth = (secret_key, "")

    async def list_refunds(self, payment_intent: str) -> list[RefundRecord]:
        """Refunds on one payment intent. One request, O(r) to map."""
        resp = await self._http.get(
            f"{BASE_URL}/refunds", params={"payment_intent": payment_intent}, auth=self._auth
        )
        resp.raise_for_status()
        return [
            RefundRecord(refund_id=r["id"], amount=r["amount"] / 100) for r in resp.json()["data"]
        ]

    async def create_refund(self, payment_intent: str, amount: float, key: str) -> RefundRecord:
        """Partial or full refund; `key` makes retries idempotent. One request."""
        resp = await self._http.post(
            f"{BASE_URL}/refunds",
            data={"payment_intent": payment_intent, "amount": to_paise(amount)},
            headers={"Idempotency-Key": key},
            auth=self._auth,
        )
        resp.raise_for_status()
        body = resp.json()
        return RefundRecord(refund_id=body["id"], amount=body["amount"] / 100)
