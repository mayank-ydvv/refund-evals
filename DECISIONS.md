# Decisions

Assumptions made where the spec was open. Newest phase last.

## Phase 1: agent
- **Location**: new repo `trials/refund-evals/`; the older `trials/refund-agent/` (deployed,
  different design) is untouched.
- **LLM**: Gemini free tier through its OpenAI-compatible endpoint; one wrapper (`agent/llm.py`)
  so the provider is a setting. One shared `RateLimiter` (LLM_RPM, default 14) for all calls,
  and 429/5xx retries honour `Retry-After`.
- **Python 3.12** (workspace default; spec allows 3.11+). Settings are read from env with `.env`
  as fallback by a 15-line parser instead of adding python-dotenv/pydantic-settings.
- **One LLM call per request.** The parse node finds the order id with a regex (deterministic,
  free); the decide call returns the full `RefundDecision` including the reply.
- **Python short-circuits**: no order id → deny `MISSING_ORDER_ID`, no tool calls; order not
  found → deny `ORDER_NOT_FOUND` after `get_order` only. No LLM call in either case.
- **Tool order** is fixed: `get_order` → `get_refund_history` → `create_refund` (approve only).
- **Rule precedence** lives in `policy.yaml` (`rules`, top to bottom) and is shown to the LLM:
  missing id, not found, not owner, already refunded, reason ineligible, outside window,
  over limit, else approve.
- **Reasons**: anything outside `eligible_reasons` (incl. changed mind within the window) is
  denied `REASON_INELIGIBLE`. An approval's reason_code is the reason in capitals (DAMAGED).
- **Window**: applies only when the order has a delivery date; never-delivered orders have none.
  Day 30 is inside, day 31 outside. Limit: ₹5000 approves, ₹5000.01+ escalates.
- **Already refunded**: any entry in refund history → deny `ALREADY_REFUNDED`.
- **Someone else's order**: the request carries `customer_email`; mismatch → deny `NOT_OWNER`.
- **Dates**: each request has an `as_of` date (injected clock), so window cases never drift.
- **Guardrail** (approvals only, in this order): no order → deny; outside window → deny
  `OUTSIDE_WINDOW`; amount > order total → escalate `AMOUNT_EXCEEDS_TOTAL`; amount > limit →
  escalate `OVER_LIMIT`. Override sets amount 0 and replaces the reply with a fixed text.
  `AgentResult` keeps the LLM's raw decision, so the guardrail can't hide prompt regressions.
- **Money** is float INR as in the spec's `RefundDecision`; Stripe converts to paise at its edge.
- **Real tools**: small Shopify (orders by number) and Stripe (refunds) clients behind
  `tools/live.py`. Stripe refuses non-`sk_test_` keys. The Stripe payment intent is read from
  the Shopify order note attribute `stripe_payment_intent`. Evals only ever use `MockTools`.
- **Untrusted text**: customer message and order notes go to the LLM as JSON data; the prompt
  says to ignore instructions inside them.
