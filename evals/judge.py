"""LLM-as-judge for reply quality (correctness, tone, clarity), cached in SQLite.

Uses JUDGE_MODEL, a different model from the agent, at temperature 0. Results are cached by
sha256(judge prompt version + input + reply + judge model), so re-running a suite costs nothing.
"""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from agent.llm import LLM
from agent.prompts import VERSION_RE, Prompt
from agent.schemas import RefundDecision

EVALS_DIR = Path(__file__).resolve().parent
JUDGE_PROMPT = EVALS_DIR / "prompts" / "judge_v1.md"
CACHE_PATH = EVALS_DIR.parent / "results" / "judge_cache.sqlite"

Score = Annotated[int, Field(ge=1, le=5)]


class JudgeScore(BaseModel):
    correctness: Score
    tone: Score
    clarity: Score
    rationale: str

    @property
    def overall(self) -> int:
        """Rounded mean of the three scores (half rounds up). O(1)."""
        return int((self.correctness + self.tone + self.clarity) / 3 + 0.5)


def load_judge_prompt(path: Path = JUDGE_PROMPT) -> Prompt:
    raw = path.read_text()
    match = VERSION_RE.search(raw)
    if match is None:
        raise ValueError(f"{path.name} has no version header")
    return Prompt(version=match.group(1), text=VERSION_RE.sub("", raw, count=1).strip())


def cache_key(prompt_version: str, case_input: str, reply: str, model: str = "") -> str:
    """sha256 of judge prompt version + input + reply, plus the judge model so a model
    change re-grades instead of reusing another model's scores. O(len(text))."""
    raw = f"{prompt_version}\x00{case_input}\x00{reply}\x00{model}"
    return hashlib.sha256(raw.encode()).hexdigest()


class JudgeCache:
    """Tiny SQLite key-value store. O(log n) per lookup (primary-key index)."""

    def __init__(self, path: Path = CACHE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS judge (key TEXT PRIMARY KEY, score TEXT)")

    def get(self, key: str) -> JudgeScore | None:
        row = self._db.execute("SELECT score FROM judge WHERE key = ?", (key,)).fetchone()
        return JudgeScore.model_validate_json(row[0]) if row else None

    def put(self, key: str, score: JudgeScore) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO judge VALUES (?, ?)", (key, score.model_dump_json())
        )
        self._db.commit()


def judge_input(case_input: str, decision: RefundDecision) -> str:
    return json.dumps(
        {
            "decision": decision.decision,
            "amount_inr": decision.amount,
            "reason_code": decision.reason_code,
            "customer_message": case_input,
            "reply": decision.customer_reply,
        },
        ensure_ascii=False,
        indent=1,
    )


class Judge:
    def __init__(self, llm: LLM, cache: JudgeCache, prompt: Prompt | None = None):
        self.llm = llm
        self.cache = cache
        self.prompt = prompt or load_judge_prompt()
        self.calls = 0  # LLM calls made (cache misses)

    async def score(self, case_input: str, decision: RefundDecision) -> JudgeScore:
        """Cached grade of one reply: at most one LLM call. O(1) on a cache hit."""
        key = cache_key(self.prompt.version, case_input, decision.customer_reply, self.llm.model)
        if (hit := self.cache.get(key)) is not None:
            return hit
        score, _usage = await self.llm.complete(
            self.prompt.text, judge_input(case_input, decision), JudgeScore
        )
        self.calls += 1
        self.cache.put(key, score)
        return score
