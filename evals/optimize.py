"""Prompt optimization: a small, reproducible search over prompt edits, scored on the MAIN
suite only. It never reads the held-out set (a test enforces this).

    python -m evals.optimize [--base agent_v1] [--base-run RUN] [--out agent_v2] [--llm real|oracle]

Candidates:
  fewshot      base prompt + worked examples picked from main (failures first, then one per
               reason code)
  instruction  base prompt + one rule clarification an LLM proposes after reading the failures
The best candidate by main accuracy (ties: fewer prompt tokens, then the base) is written to
agent/prompts/<out>.md. Compare it with the base on the held-out suite using the harness.
"""

import argparse
import asyncio
import json
import sys
import time

from pydantic import BaseModel

from agent.config import Settings
from agent.graph import Agent
from agent.guardrails import days_since_delivery
from agent.llm import LLM, FakeLLM, RateLimiter, make_llm
from agent.prompts import PROMPTS_DIR, Prompt, load_prompt
from evals.harness import RunMeta, git_commit, new_run_id, oracle_llm, run_suite
from evals.loader import SUITE_FILES, Case, dataset_version, load_suite
from evals.report import MAX_ERROR_RATE
from evals.store import ResultRow, load_run, save_results

TRAIN_SUITE = "main"  # the only suite this module may touch
MAX_EXAMPLES = 6


class Candidate(BaseModel):
    name: str
    prompt: Prompt
    accuracy: float = 0.0
    passed: int = 0
    n: int = 0
    input_tokens: int = 0
    errors: int = 0

    @property
    def valid(self) -> bool:
        """Too many errors (e.g. the API quota) make the accuracy meaningless."""
        return self.n > 0 and self.errors / self.n <= MAX_ERROR_RATE

    run_id: str = ""


class Proposal(BaseModel):
    instruction: str


def order_facts(case: Case) -> dict[str, object]:
    """Compact view of what the agent saw, for examples and failure reports. O(items)."""
    if case.order is None:
        return {"order": None}
    return {
        "order_total": case.order.total,
        "items": {i.sku: f"{i.quantity} x ₹{i.price:g}" for i in case.order.items},
        "days_since_delivery": days_since_delivery(case.order, case.as_of),
        "email_matches": case.customer_email == case.order.customer_email,
        "refund_history": [r.amount for r in case.history],
    }


def render_example(case: Case) -> str:
    """One worked example: message, facts, correct JSON. O(items)."""
    e = case.expected
    answer = {"decision": e.decision, "amount": e.amount, "reason_code": e.reason_code}
    return (
        f"Customer: {case.input}\nFacts: {json.dumps(order_facts(case), ensure_ascii=False)}\n"
        f"Correct: {json.dumps(answer)}"
    )


def pick_examples(cases: list[Case], failed_ids: set[str], k: int = MAX_EXAMPLES) -> list[Case]:
    """Failures first, then the first case of each not-yet-covered reason code, up to k.
    Only cases that reach the LLM (an order was found). O(n)."""
    usable = [c for c in cases if c.order is not None and c.facts.order_id]
    picked = [c for c in usable if c.id in failed_ids][:k]
    codes = {c.expected.reason_code for c in picked}
    for c in usable:
        if len(picked) >= k:
            break
        if c.expected.reason_code not in codes:
            picked.append(c)
            codes.add(c.expected.reason_code)
    return picked


def with_section(base: Prompt, version: str, heading: str, body: str) -> Prompt:
    """Insert a section just before the final 'Return only JSON' line. O(len(prompt))."""
    marker = "Return only JSON"
    head, _, tail = base.text.rpartition(marker)
    text = (
        f"{head}## {heading}\n{body}\n\n{marker}{tail}"
        if head
        else f"{base.text}\n\n## {heading}\n{body}"
    )
    return Prompt(version=version, text=text)


def failure_report(cases: list[Case], rows: list[ResultRow]) -> str:
    """Failures as JSON lines for the proposer. O(n) with a dict join."""
    by_id = {c.id: c for c in cases}
    lines = []
    for r in rows:
        if not r.passed and r.case_id in by_id:
            c = by_id[r.case_id]
            lines.append(json.dumps({
                "customer": c.input, "facts": order_facts(c),
                "expected": [c.expected.decision, c.expected.reason_code],
                "agent_said": [r.decision, r.reason_code],
            }, ensure_ascii=False))  # fmt: skip
    return "\n".join(lines)


PROPOSER_SYSTEM = (
    "You improve the instructions of a refund agent. You get its prompt and the cases it got "
    "wrong. Write ONE short, general instruction (max 2 sentences) that would fix this kind of "
    "mistake without hurting other cases. Don't mention specific orders, ids or amounts. "
    'Return JSON: {"instruction": "..."}'
)


async def propose_instruction(llm: LLM, base: Prompt, failures: str) -> str | None:
    if not failures:
        return None
    user = f"## Agent prompt\n{base.text}\n\n## Cases it got wrong\n{failures}"
    proposal, _ = await llm.complete(PROPOSER_SYSTEM, user, Proposal)
    return proposal.instruction.strip() or None


async def evaluate(cand: Candidate, cases: list[Case], llm: LLM, concurrency: int) -> Candidate:
    """Run one candidate on the training cases and store the rows. O(n) LLM calls."""
    agent = Agent(llm, prompt=cand.prompt)
    meta = RunMeta(run_id=new_run_id(), git_commit=git_commit(), prompt_ver=cand.prompt.version,
                   dataset_ver=dataset_version(SUITE_FILES[TRAIN_SUITE]), suite=TRAIN_SUITE,
                   model=llm.model)  # fmt: skip
    rows = await run_suite(agent, cases, meta, concurrency=concurrency)
    await save_results(rows, Settings.load().database_url)
    passed = sum(r.passed for r in rows)
    return cand.model_copy(update={
        "accuracy": passed / len(rows), "passed": passed, "n": len(rows), "run_id": meta.run_id,
        "input_tokens": sum(r.input_tokens for r in rows),
        "errors": sum(r.error is not None for r in rows),
    })  # fmt: skip


def best(candidates: list[Candidate]) -> Candidate:
    """Highest accuracy among valid candidates; ties go to fewer prompt tokens, then to the
    earliest (the base). Raises if none is valid: no result beats a quota-made one."""
    valid = [(i, c) for i, c in enumerate(candidates) if c.valid]
    if not valid:
        raise RuntimeError("every candidate errored on more than 5% of cases (API quota?)")
    return max(valid, key=lambda ic: (ic[1].accuracy, -ic[1].input_tokens, -ic[0]))[1]


def write_prompt(prompt: Prompt, name: str) -> None:
    (PROMPTS_DIR / f"{name}.md").write_text(f"<!-- version: {prompt.version} -->\n{prompt.text}\n")


def llms(mode: str, cases: list[Case]) -> tuple[LLM, LLM]:
    """(agent LLM, proposer LLM)."""
    if mode == "oracle":
        return oracle_llm(cases), FakeLLM(
            lambda _s, _u: Proposal(instruction="Check rules in order.")
        )
    settings = Settings.load()
    limiter = RateLimiter(settings.llm_rpm)
    return (make_llm(settings, settings.agent_model, limiter),
            make_llm(settings, settings.judge_model, limiter))  # fmt: skip


async def base_candidate(
    args: argparse.Namespace, cases: list[Case], llm: LLM
) -> tuple[Candidate, list[ResultRow]]:
    """Score the base prompt: reuse a stored run if given, else run it. O(n)."""
    url = Settings.load().database_url
    base = Candidate(name="base", prompt=load_prompt(args.base))
    if not args.base_run:
        base = await evaluate(base, cases, llm, args.concurrency)
        return base, await load_run(base.run_id, url)
    rows = await load_run(args.base_run, url)
    passed = sum(r.passed for r in rows)
    tokens = sum(r.input_tokens for r in rows)
    errors = sum(r.error is not None for r in rows)
    stats = {"accuracy": passed / len(rows), "passed": passed, "n": len(rows),
             "run_id": args.base_run, "input_tokens": tokens, "errors": errors}  # fmt: skip
    return base.model_copy(update=stats), rows


async def make_candidates(
    args: argparse.Namespace, base: Candidate, cases: list[Case], rows: list[ResultRow],
    proposer: LLM,
) -> list[Candidate]:  # fmt: skip
    """Base + few-shot + (if there are failures) an LLM-proposed instruction."""
    failed = {r.case_id for r in rows if not r.passed}
    examples = "\n\n".join(render_example(c) for c in pick_examples(cases, failed))
    fewshot = with_section(base.prompt, f"{args.out}.fewshot", "Worked examples", examples)
    candidates = [base, Candidate(name="fewshot", prompt=fewshot)]
    instruction = await propose_instruction(proposer, base.prompt, failure_report(cases, rows))
    if instruction:
        print(f"proposed instruction: {instruction}")
        text = f"- {instruction}"
        guided = with_section(base.prompt, f"{args.out}.instruction", "Extra guidance", text)
        candidates.append(Candidate(name="instruction", prompt=guided))
    return candidates


async def main(args: argparse.Namespace) -> int:
    cases = load_suite(TRAIN_SUITE)
    agent_llm, proposer = llms(args.llm, cases)
    base, rows = await base_candidate(args, cases, agent_llm)
    failed = sorted(r.case_id for r in rows if not r.passed)
    print(f"base {base.prompt.version}: {base.passed}/{base.n}; failures: {failed}")
    candidates = await make_candidates(args, base, cases, rows, proposer)
    for i, cand in enumerate(candidates[1:], start=1):
        candidates[i] = await evaluate(cand, cases, agent_llm, args.concurrency)
        c = candidates[i]
        flag = "" if c.valid else f" DISQUALIFIED: {c.errors} errors"
        print(f"{cand.name}: {c.passed}/{c.n} (run {c.run_id}){flag}")
    winner = best(candidates)
    write_prompt(Prompt(version=args.out, text=winner.prompt.text), args.out)
    print(f"winner: {winner.name} -> agent/prompts/{args.out}.md "
          f"({winner.passed}/{winner.n} on {TRAIN_SUITE})")  # fmt: skip
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", default="agent_v1")
    p.add_argument("--base-run", help="reuse a stored main run of the base prompt")
    p.add_argument("--out", default="agent_v2")
    p.add_argument("--llm", choices=["real", "oracle"], default="real")
    p.add_argument("--concurrency", type=int, default=8)
    return p.parse_args(argv)


if __name__ == "__main__":
    start = time.perf_counter()
    code = asyncio.run(main(parse_args()))
    print(f"{time.perf_counter() - start:.0f}s")
    sys.exit(code)
