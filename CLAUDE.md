# refund-evals

A LangGraph refund agent (approve / deny / escalate) plus the eval system that measures it and
gates CI. The evals are the main deliverable. Spec decisions go in `DECISIONS.md`.
Build phase by phase; announce each phase and keep going; commit each as `phase-N: <what>`.

## Stack
Python 3.12 + uv, LangGraph, Pydantic v2, httpx; pytest (+asyncio, cov), respx, ruff.
LLM: Gemini free tier via OpenAI-compatible API (`agent/llm.py`, the only LLM client).

## Commands
- `make test` / `uv run pytest -q` (offline, fake LLM); `make lint`
- `make db` (Postgres :5433); `uv run python -m evals.harness --suite main|holdout|smoke [--llm oracle]`
- `uv run python -m evals.report [RUN|latest] [--gate] [--compare A B]` → reports/latest.md
- `make web` — builds `web/` (pnpm) and serves the web app on 127.0.0.1:8100 (`server/app.py`)
- `uv run python -m evals.loader --stats` — dataset counts; `uv run python -m agent.graph --demo` — one case on mock tools (real LLM if LLM_API_KEY set)

## Layout
- `policy.yaml` — numbers + rule precedence; read by agent, guardrail, oracle, scorers
- `agent/graph.py` — `Agent.run(request, tools)`; nodes parse→fetch→decide→guardrail→act→reply
- `agent/guardrails.py` (pure), `agent/llm.py` (wrapper, RateLimiter, FakeLLM), `agent/schemas.py`
- `agent/prompts/<name>.md` — versioned prompts (`<!-- version: x -->` header, `{{policy}}`)
- `evals/cases.jsonl`, `holdout.jsonl` (never tune on it); `loader.py` (Case), `oracle.py` (true answer)
- `evals/harness.py` (async runner), `scorers.py`, `store.py` (Postgres or results/*.csv), `pricing.py`,
  `stats.py` (Wilson, McNemar, bootstrap), `report.py` (summary, compare, gate)
- `evals/judge.py` (SQLite-cached LLM judge, `--judge`), `evals/calibration/calibrate.py` (kappa)
- `agent/tracing.py` (TRACING=off|langfuse|langsmith); `.github/workflows/evals.yml`; baseline `evals/baseline/main.csv`
- `server/app.py` (FastAPI over harness/report/store), `server/jobs.py` (one run at a time); `web/` Vite+React UI
- `tools/` — `Tools` protocol, `MockTools` (call log), Shopify/Stripe clients, `LiveTools`

## Gotchas
- Tools are passed per run in the graph config (`configurable.tools`), not in state.
- Amounts are float INR; ₹1 tolerance in scorers. Each request has a fixed `as_of` date.
- Gemini free tier = 500 requests/day/model: a per-day 429 raises `QuotaExhausted` at once (no retries).
- Never use live Stripe keys: `StripeClient` refuses anything but `sk_test_`.
