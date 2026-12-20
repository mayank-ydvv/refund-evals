.PHONY: setup test lint demo cov-scorers db eval eval-smoke

setup:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

demo:
	uv run python -m agent.graph --demo

cov-scorers:
	uv run pytest -q tests/test_scorers.py --cov=evals.scorers --cov-branch --cov-fail-under=100

db:
	docker compose up -d --wait

eval:
	uv run python -m evals.harness --suite main

eval-smoke:
	uv run python -m evals.harness --suite smoke
