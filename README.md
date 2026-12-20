# refund-evals

A refund-handling AI agent (LangGraph: approve / deny / escalate) and an automated evaluation
system that measures it and blocks regressions in CI.

## Quickstart
```bash
make setup          # uv sync
make test           # offline tests, fake LLM
make demo           # one request through the agent on mock tools
```
Copy `.env.example` to `.env` and set `LLM_API_KEY` (Google AI Studio key) to use a real model.
