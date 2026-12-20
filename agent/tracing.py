"""Optional tracing of graph runs, chosen by TRACING=off|langfuse|langsmith (default off).

Each traced run yields LangChain callbacks to pass to the graph and, afterwards, a trace URL
that the eval harness stores with the result.
- langfuse: needs the `tracing` extra (`uv sync --extra tracing`) and LANGFUSE_* env vars.
- langsmith: needs LANGSMITH_API_KEY; project from LANGSMITH_PROJECT (default refund-evals).
"""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)
MODES = ("off", "langfuse", "langsmith")


class TraceHandle:
    """Callbacks for one run, plus a way to read its URL once the run is done."""

    def __init__(self, callbacks: list[Any] | None = None, tracer: Any = None):
        self.callbacks = callbacks or []
        self._tracer = tracer  # LangSmith tracer, or Langfuse handler (in callbacks)

    def url(self) -> str | None:
        try:
            if self._tracer is not None:
                return str(self._tracer.get_run_url())
            for cb in self.callbacks:
                if trace_id := getattr(cb, "last_trace_id", None):
                    from langfuse import get_client

                    return get_client().get_trace_url(trace_id=trace_id)
        except Exception as exc:  # a tracing problem must never fail an eval case
            log.warning("could not get trace URL: %s", exc)
        return None


@contextmanager
def traced(mode: str, name: str) -> Iterator[TraceHandle]:
    """Wrap one graph run. With mode 'off' this is a no-op handle. O(1)."""
    if mode not in MODES:
        raise ValueError(f"TRACING must be one of {MODES}, got {mode!r}")
    if mode == "langfuse":
        from langfuse.langchain import CallbackHandler

        yield TraceHandle(callbacks=[CallbackHandler()])
    elif mode == "langsmith":
        from langchain_core.tracers.context import tracing_v2_enabled

        project = os.environ.get("LANGSMITH_PROJECT", "refund-evals")
        with tracing_v2_enabled(project_name=project, tags=[name]) as tracer:
            yield TraceHandle(tracer=tracer)
    else:
        yield TraceHandle()
