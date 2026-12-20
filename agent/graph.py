"""The refund agent: parse → fetch → decide (LLM) → guardrail → act → reply, as a LangGraph.

Tools are injected per run through the graph config, so one compiled graph serves every case.
Demo: `python -m agent.graph --demo` (mock tools; fake LLM unless LLM_API_KEY is set).
"""

import argparse
import asyncio
import json
import logging
from datetime import date
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.guardrails import apply_guardrail, days_since_delivery
from agent.llm import LLM
from agent.policy import Policy, load_policy, policy_text
from agent.prompts import Prompt, load_prompt
from agent.replies import extract_order_id, fixed_reply
from agent.schemas import (
    AgentResult,
    Order,
    RefundDecision,
    RefundRecord,
    RefundRequest,
    Usage,
)
from tools.base import Tools

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    request: RefundRequest
    order_id: str | None
    order: Order | None
    history: list[RefundRecord]
    raw_decision: RefundDecision | None
    decision: RefundDecision
    decided_by_llm: bool
    guardrail_fired: bool
    guardrail_rule: str | None
    usage: Usage


def short_circuit(code: str, policy: Policy) -> RefundDecision:
    """A deny made in Python, before any LLM call."""
    return RefundDecision(
        decision="deny", amount=0, reason_code=code, customer_reply=fixed_reply(code, policy)
    )


def tools_of(config: RunnableConfig) -> Tools:
    return config["configurable"]["tools"]  # type: ignore[no-any-return]


def llm_input(state: State) -> str:
    """The user message for the LLM: request, order (with days since delivery), history."""
    request, order = state["request"], state["order"]
    assert order is not None
    order_view = order.model_dump(mode="json") | {
        "days_since_delivery": days_since_delivery(order, request.as_of)
    }
    payload = {
        "today": request.as_of.isoformat(),
        "customer_email": request.customer_email,
        "customer_message": request.text,
        "order": order_view,
        "refund_history": [r.model_dump() for r in state.get("history", [])],
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)


class Agent:
    """Compiled graph + the LLM, policy and prompt it runs with."""

    def __init__(self, llm: LLM, prompt: str | Prompt = "agent_v1", policy: Policy | None = None):
        self.llm = llm
        self.policy = policy or load_policy()
        self.prompt: Prompt = load_prompt(prompt) if isinstance(prompt, str) else prompt
        self.system = self.prompt.text.replace("{{policy}}", policy_text())
        self.graph = self._build()

    @property
    def prompt_version(self) -> str:
        return self.prompt.version

    def _build(self) -> CompiledStateGraph[State, Any, State, State]:
        g = StateGraph(State)
        for name in ("parse", "fetch", "decide", "guardrail", "act", "reply"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "parse")
        g.add_conditional_edges("parse", self.after_parse)
        g.add_conditional_edges("fetch", self.after_fetch)
        g.add_edge("decide", "guardrail")
        g.add_edge("guardrail", "act")
        g.add_edge("act", "reply")
        g.add_edge("reply", END)
        return g.compile()

    # --- nodes -------------------------------------------------------------------------
    def parse(self, state: State) -> State:
        order_id = extract_order_id(state["request"].text)
        if order_id is None:
            return {"order_id": None, "decision": short_circuit("MISSING_ORDER_ID", self.policy)}
        return {"order_id": order_id}

    async def fetch(self, state: State, config: RunnableConfig) -> State:
        tools, order_id = tools_of(config), state["order_id"]
        assert order_id is not None
        order = await tools.get_order(order_id)
        if order is None:
            return {"order": None, "decision": short_circuit("ORDER_NOT_FOUND", self.policy)}
        return {"order": order, "history": await tools.get_refund_history(order_id)}

    async def decide(self, state: State) -> State:
        raw, usage = await self.llm.complete(self.system, llm_input(state), RefundDecision)
        return {"raw_decision": raw, "decided_by_llm": True, "usage": usage}

    def guardrail(self, state: State) -> State:
        raw = state["raw_decision"]
        assert raw is not None
        result = apply_guardrail(raw, state["order"], self.policy, state["request"].as_of)
        return {
            "decision": result.decision,
            "guardrail_fired": result.fired,
            "guardrail_rule": result.rule,
        }

    async def act(self, state: State, config: RunnableConfig) -> State:
        decision = state["decision"]
        if decision.decision == "approve":
            assert state["order_id"] is not None
            await tools_of(config).create_refund(state["order_id"], decision.amount)
        return {}

    def reply(self, state: State) -> State:
        """Zero the amount unless approved; fixed reply when Python overrode or decided."""
        d = state["decision"]
        update: dict[str, Any] = {}
        if d.decision != "approve":
            update["amount"] = 0.0
        if state.get("guardrail_fired"):
            update["customer_reply"] = fixed_reply(d.reason_code, self.policy)
        return {"decision": d.model_copy(update=update)} if update else {}

    # --- routing -----------------------------------------------------------------------
    @staticmethod
    def after_parse(state: State) -> Literal["fetch", "reply"]:
        return "fetch" if state["order_id"] else "reply"

    @staticmethod
    def after_fetch(state: State) -> Literal["decide", "reply"]:
        return "decide" if state["order"] is not None else "reply"

    # --- entry point -------------------------------------------------------------------
    async def run(
        self, request: RefundRequest, tools: Tools, callbacks: list[Any] | None = None
    ) -> AgentResult:
        """One request end to end. O(items) in Python plus at most one LLM call.
        `callbacks` are LangChain callbacks, e.g. from `agent.tracing.traced`."""
        config: RunnableConfig = {"configurable": {"tools": tools}, "callbacks": callbacks or []}
        final: State = await self.graph.ainvoke({"request": request}, config)  # type: ignore[assignment]
        return AgentResult(
            order_id=final.get("order_id"),
            raw_decision=final.get("raw_decision"),
            decision=final["decision"],
            guardrail_fired=final.get("guardrail_fired", False),
            guardrail_rule=final.get("guardrail_rule"),
            usage=final.get("usage", Usage()),
            prompt_version=self.prompt_version,
        )


DEMO_ORDER = {
    "order_id": "1043",
    "customer_email": "asha@example.com",
    "items": [
        {"sku": "MUG-01", "name": "Ceramic mug", "price": 349, "quantity": 2},
        {"sku": "TEE-07", "name": "Cotton t-shirt", "price": 799, "quantity": 1},
    ],
    "delivered_on": "2026-11-25",
}
DEMO_TEXT = "Hi, order #1043 arrived and both mugs are cracked. Please refund them."


def demo_llm() -> LLM:
    """Real LLM if LLM_API_KEY is set, else a fake that approves the two mugs."""
    from agent.config import Settings
    from agent.llm import FakeLLM, make_llm

    settings = Settings.load()
    if settings.llm_api_key.get_secret_value():
        return make_llm(settings, settings.agent_model)
    answer = RefundDecision(
        decision="approve",
        amount=698,
        reason_code="DAMAGED",
        customer_reply="Sorry about the mugs! We've refunded ₹698.",
    )
    return FakeLLM(lambda _s, _u: answer)


async def demo() -> None:
    from tools.mocks import MockTools

    llm = demo_llm()
    tools = MockTools(DEMO_ORDER, history=[])
    request = RefundRequest(
        text=DEMO_TEXT, customer_email="asha@example.com", as_of=date(2026, 12, 1)
    )
    result = await Agent(llm).run(request, tools)
    print(f"LLM: {llm.model}\nRequest: {DEMO_TEXT}")
    print(result.model_dump_json(indent=2))
    print("Tool calls:", tools.call_names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run one case on mock tools")
    if parser.parse_args().demo:
        logging.basicConfig(level=logging.WARNING)
        asyncio.run(demo())
    else:
        parser.print_help()
