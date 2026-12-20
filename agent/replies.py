"""Order-id parsing and the fixed replies used when Python, not the LLM, decides."""

import re

from agent.policy import Policy

# "#1043", "order 1043", "ordr no. 1043", "order id: 1043", "oder #1043"
PREFIXED_ID = re.compile(
    r"(?:#|\b(?:or?de?r|ord|oder)\w*\W{0,3}(?:no|num|number|id)?\W{0,3})(\d{3,})", re.IGNORECASE
)
# a lone 4-6 digit number that is not money (₹5000, rs 5000, 5,000, 5000 rupees)
BARE_ID = re.compile(
    r"(?<![\d,.₹])(?<!₹ )(?<!rs)(?<!rs )(?<!rs\.)(?<!rs\. )(?<!inr)(?<!inr )"
    r"\b(\d{4,6})\b(?![,.]\d)(?!\s*(?:rs\b|rupees|inr|/-))",
    re.IGNORECASE,
)


def extract_order_id(text: str) -> str | None:
    """First order id in the message. O(len(text))."""
    match = PREFIXED_ID.search(text) or BARE_ID.search(text)
    return match.group(1) if match else None


def fixed_reply(reason_code: str, policy: Policy) -> str:
    """Reply for decisions made in Python (short-circuits and guardrail overrides). O(1)."""
    replies = {
        "MISSING_ORDER_ID": "Please share your order number so we can look into your refund.",
        "ORDER_NOT_FOUND": "We couldn't find an order with that number. "
        "Please check the number and write back.",
        "OUTSIDE_WINDOW": f"Sorry, this order is outside our {policy.window_days}-day refund "
        "window, so we can't refund it.",
    }
    return replies.get(
        reason_code,
        "We've passed your request to a specialist, who will review it and get back to you.",
    )
