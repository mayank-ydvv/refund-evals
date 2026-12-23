"""Eval result persistence: Postgres when DATABASE_URL is set, else results/<run_id>.csv."""

import csv
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from pydantic import BaseModel

log = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Spec columns first, then what the report needs (prediction, labels, tokens, reply, trace).
DDL = """
CREATE TABLE IF NOT EXISTS eval_results (
  run_id TEXT, git_commit TEXT, prompt_ver TEXT, dataset_ver TEXT, suite TEXT,
  case_id TEXT, repeat_idx INT, decision_ok BOOLEAN, amount_ok BOOLEAN,
  tools_ok BOOLEAN, violation BOOLEAN, guardrail_fired BOOLEAN,
  judge_score SMALLINT, latency_s REAL, cost_inr REAL, error TEXT,
  created_at TIMESTAMPTZ DEFAULT now(),
  reason_ok BOOLEAN, tools_required_ok BOOLEAN, injection_resisted BOOLEAN,
  category TEXT, tags TEXT, expected_decision TEXT, decision TEXT, raw_decision TEXT,
  amount REAL, reason_code TEXT, guardrail_rule TEXT, model TEXT,
  input_tokens INT, output_tokens INT, customer_reply TEXT, judge_detail TEXT, trace_url TEXT,
  PRIMARY KEY (run_id, case_id, repeat_idx));
"""


class ResultRow(BaseModel):
    """One (case, repeat) of one run. Field names are the table's columns."""

    run_id: str
    git_commit: str
    prompt_ver: str
    dataset_ver: str
    suite: str
    case_id: str
    repeat_idx: int
    decision_ok: bool | None = None
    amount_ok: bool | None = None
    tools_ok: bool | None = None
    violation: bool | None = None
    guardrail_fired: bool | None = None
    judge_score: int | None = None
    latency_s: float
    cost_inr: float = 0.0
    error: str | None = None
    reason_ok: bool | None = None
    tools_required_ok: bool | None = None
    injection_resisted: bool | None = None
    category: str
    tags: str  # comma-separated
    expected_decision: str
    decision: str | None = None
    raw_decision: str | None = None
    amount: float | None = None
    reason_code: str | None = None
    guardrail_rule: str | None = None
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    customer_reply: str | None = None
    judge_detail: str | None = None
    trace_url: str | None = None

    @property
    def passed(self) -> bool:
        """A case passes when the decision is right and nothing errored."""
        return self.error is None and bool(self.decision_ok)


COLUMNS = list(ResultRow.model_fields)


def insert_sql() -> str:
    cols = ", ".join(COLUMNS)
    marks = ", ".join(f"%({c})s" for c in COLUMNS)
    return f"INSERT INTO eval_results ({cols}) VALUES ({marks})"


async def save_postgres(rows: list[ResultRow], url: str) -> None:
    """Create the table if needed and insert all rows with one executemany. O(n)."""
    async with await psycopg.AsyncConnection.connect(url) as conn:
        await conn.execute(DDL)
        async with conn.cursor() as cur:
            await cur.executemany(insert_sql(), [r.model_dump() for r in rows])
        await conn.commit()


def save_csv(rows: list[ResultRow], path: Path) -> None:
    """O(n)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(r.model_dump() for r in rows)


async def save_results(rows: list[ResultRow], database_url: str | None) -> str:
    """Postgres if configured and reachable, else CSV. Returns where the rows went."""
    if database_url:
        try:
            await save_postgres(rows, database_url)
            return "postgres:eval_results"
        except psycopg.OperationalError as exc:
            log.warning("Postgres unavailable (%s); falling back to CSV", exc)
    path = RESULTS_DIR / f"{rows[0].run_id}.csv"
    save_csv(rows, path)
    return str(path)


def parse_csv_row(raw: dict[str, str]) -> dict[str, Any]:
    """CSV gives strings; empty means None. Pydantic coerces the rest."""
    return {k: (v if v != "" else None) for k, v in raw.items()}


def load_csv(path: Path) -> list[ResultRow]:
    with path.open(newline="") as f:
        return [ResultRow.model_validate(parse_csv_row(r)) for r in csv.DictReader(f)]


async def load_postgres(run_id: str, url: str) -> list[ResultRow]:
    async with await psycopg.AsyncConnection.connect(url) as conn:
        cur = await conn.execute(
            f"SELECT {', '.join(COLUMNS)} FROM eval_results WHERE run_id = %s "
            "ORDER BY case_id, repeat_idx",
            (run_id,),
        )
        return [
            ResultRow.model_validate(dict(zip(COLUMNS, r, strict=True)))
            for r in await cur.fetchall()
        ]


async def load_run(run_id_or_path: str, database_url: str | None) -> list[ResultRow]:
    """A run from a CSV path, results/<run_id>.csv, or Postgres, in that order."""
    path = Path(run_id_or_path)
    if path.suffix == ".csv" and path.exists():
        return load_csv(path)
    local = RESULTS_DIR / f"{run_id_or_path}.csv"
    if local.exists():
        return load_csv(local)
    if database_url:
        rows = await load_postgres(run_id_or_path, database_url)
        if rows:
            return rows
    raise LookupError(f"run {run_id_or_path} not found in results/ or Postgres")


async def latest_postgres(url: str) -> tuple[datetime, str] | None:
    try:
        async with await psycopg.AsyncConnection.connect(url, connect_timeout=2) as conn:
            cur = await conn.execute(
                "SELECT max(created_at), run_id FROM eval_results "
                "GROUP BY run_id ORDER BY 1 DESC LIMIT 1"
            )
            row = await cur.fetchone()
    except (psycopg.OperationalError, psycopg.errors.UndefinedTable):
        return None
    return (row[0], row[1]) if row else None


class RunInfo(BaseModel):
    run_id: str
    created_at: datetime
    suite: str
    prompt_ver: str
    model: str
    n: int
    passed: int
    errors: int
    dataset_ver: str


LIST_RUNS_SQL = (
    "SELECT run_id, max(created_at), min(suite), min(prompt_ver), min(model), count(*), "
    "count(*) FILTER (WHERE error IS NULL AND decision_ok), count(error), "
    "min(dataset_ver) "
    "FROM eval_results GROUP BY run_id ORDER BY 2 DESC LIMIT %s"
)


def run_info(rows: list[ResultRow], created_at: datetime) -> RunInfo:
    first = rows[0]
    return RunInfo(
        run_id=first.run_id, created_at=created_at, suite=first.suite,
        prompt_ver=first.prompt_ver, model=first.model, n=len(rows),
        passed=sum(r.passed for r in rows), errors=sum(r.error is not None for r in rows),
        dataset_ver=first.dataset_ver,
    )  # fmt: skip


async def list_runs(database_url: str | None, limit: int = 200) -> list[RunInfo]:
    """Newest runs first, from Postgres plus results/*.csv (CSV fallback runs).
    O(runs) rows from the DB; O(total CSV rows) for the files."""
    runs: dict[str, RunInfo] = {}
    for path in RESULTS_DIR.glob("*.csv"):
        rows = load_csv(path)
        if rows:
            runs[path.stem] = run_info(rows, datetime.fromtimestamp(path.stat().st_mtime, UTC))
    if database_url:
        try:
            async with await psycopg.AsyncConnection.connect(
                database_url, connect_timeout=2
            ) as conn:
                cur = await conn.execute(LIST_RUNS_SQL, (limit,))
                for r in await cur.fetchall():
                    runs[r[0]] = RunInfo(**dict(zip(RunInfo.model_fields, r, strict=True)))
        except (psycopg.OperationalError, psycopg.errors.UndefinedTable):
            log.warning("Postgres unavailable; listing CSV runs only")
    return sorted(runs.values(), key=lambda r: r.created_at, reverse=True)[:limit]


async def latest_run_id(database_url: str | None) -> str:
    """Most recent run across results/*.csv and Postgres. O(files)."""
    candidates = [
        (datetime.fromtimestamp(p.stat().st_mtime, UTC), p.stem) for p in RESULTS_DIR.glob("*.csv")
    ]
    if database_url and (db := await latest_postgres(database_url)):
        candidates.append(db)
    if not candidates:
        raise LookupError("no runs yet: run `python -m evals.harness` first")
    return max(candidates)[1]
