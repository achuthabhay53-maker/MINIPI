"""Local tracing: one JSONL file per session with every model and tool call.

Each line is an event: type (llm | tool), name, duration, token counts, and
truncated input/output. Needs no account or network. Disable with MINIPI_TRACE=0.

Privacy note: tool arguments and outputs (file contents, command output) are
written to disk, truncated to `MAX_FIELD` chars. Traces stay on your machine.

For hosted tracing, LangGraph also supports LangSmith with environment
variables only (see README); this module is independent of it.
"""
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

MAX_FIELD = 500
TRACE_DIR = Path.home() / ".minipi" / "traces"


def enabled() -> bool:
    return os.getenv("MINIPI_TRACE", "1") != "0"


def trace_path(thread: str) -> Path:
    return TRACE_DIR / f"{thread}.jsonl"


def _clip(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= MAX_FIELD else text[:MAX_FIELD] + "...[truncated]"


class TraceHandler(BaseCallbackHandler):
    """LangChain callback handler that appends one JSON line per finished call."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._starts: dict[Any, tuple[float, str, Any]] = {}
        self._lock = threading.Lock()

    # -- plumbing -----------------------------------------------------------
    def _begin(self, run_id, name, payload=None):
        self._starts[run_id] = (time.perf_counter(), name, payload)

    def _emit(self, run_id, type_: str, **fields):
        started, name, payload = self._starts.pop(run_id, (time.perf_counter(), "?", None))
        event = {"ts": time.time(), "type": type_, "name": name,
                 "duration_ms": round((time.perf_counter() - started) * 1000, 1), **fields}
        if payload is not None:
            event["input"] = _clip(payload)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    # -- model calls --------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        name = (kwargs.get("metadata") or {}).get("ls_model_name") or "model"
        self._begin(run_id, name)

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = {}
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (IndexError, AttributeError):
            pass
        self._emit(run_id, "llm",
                   input_tokens=usage.get("input_tokens", 0),
                   output_tokens=usage.get("output_tokens", 0),
                   total_tokens=usage.get("total_tokens", 0))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._emit(run_id, "llm", error=_clip(f"{type(error).__name__}: {error}"))

    # -- tool calls ---------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._begin(run_id, (serialized or {}).get("name") or kwargs.get("name") or "tool",
                    input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):
        content = getattr(output, "content", output)
        self._emit(run_id, "tool", output=_clip(content))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._emit(run_id, "tool", error=_clip(f"{type(error).__name__}: {error}"))


def load_events(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def summarize(events: list[dict]) -> dict:
    """Totals plus per-tool counts, for the /trace command and tests."""
    llm = [e for e in events if e["type"] == "llm"]
    tools = [e for e in events if e["type"] == "tool"]
    by_tool: dict[str, dict] = {}
    for e in tools:
        row = by_tool.setdefault(e["name"], {"calls": 0, "errors": 0, "ms": 0.0})
        row["calls"] += 1
        row["errors"] += 1 if "error" in e else 0
        row["ms"] += e["duration_ms"]
    return {
        "llm_calls": len(llm),
        "tool_calls": len(tools),
        "errors": sum(1 for e in events if "error" in e),
        "input_tokens": sum(e.get("input_tokens", 0) for e in llm),
        "output_tokens": sum(e.get("output_tokens", 0) for e in llm),
        "total_tokens": sum(e.get("total_tokens", 0) for e in llm),
        "llm_ms": round(sum(e["duration_ms"] for e in llm), 1),
        "tool_ms": round(sum(e["duration_ms"] for e in tools), 1),
        "by_tool": by_tool,
    }
