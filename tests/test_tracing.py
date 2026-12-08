import io
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.checkpoint.memory import MemorySaver
from rich.console import Console

from minipi import tracing
from minipi.agent import build_graph
from minipi.cli import print_trace


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tracing, "TRACE_DIR", tmp_path / "traces")
    return tmp_path


def traced_run(script, tmp_path):
    path = tmp_path / "t.jsonl"
    graph = build_graph(MemorySaver(), model=ToolFake(messages=iter(script)))
    cfg = {"configurable": {"thread_id": "t"},
           "callbacks": [tracing.TraceHandler(path)]}
    graph.invoke({"messages": [("user", "go")]}, cfg)
    return tracing.load_events(path)


def call(name, args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def test_records_model_and_tool_events(workspace):
    (workspace / "f.txt").write_text("hello")
    ev = traced_run([call("read_file", {"path": "f.txt"}), AIMessage("done")], workspace)
    assert [e["type"] for e in ev] == ["llm", "tool", "llm"]
    tool = ev[1]
    assert tool["name"] == "read_file" and "hello" in tool["output"]
    assert "f.txt" in tool["input"] and tool["duration_ms"] >= 0


def test_tool_errors_are_recorded(workspace):
    ev = traced_run([call("read_file", {"path": "missing.txt"}), AIMessage("done")], workspace)
    tool = next(e for e in ev if e["type"] == "tool")
    # run_tools catches the exception and returns "Error: ..." as the tool output
    assert "Error" in tool.get("output", "") or "error" in tool


def test_token_usage_is_captured():
    h = tracing.TraceHandler(tracing.TRACE_DIR / "u.jsonl")
    rid = uuid.uuid4()
    h.on_chat_model_start({}, [[]], run_id=rid)
    msg = AIMessage("hi", usage_metadata={"input_tokens": 10, "output_tokens": 5,
                                          "total_tokens": 15})
    h.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=rid)
    (e,) = tracing.load_events(tracing.TRACE_DIR / "u.jsonl")
    assert (e["input_tokens"], e["output_tokens"], e["total_tokens"]) == (10, 5, 15)


def test_long_fields_are_truncated():
    assert len(tracing._clip("x" * 10_000)) < tracing.MAX_FIELD + 30


def test_summarize_totals():
    events = [
        {"type": "llm", "name": "m", "duration_ms": 100, "input_tokens": 10,
         "output_tokens": 5, "total_tokens": 15},
        {"type": "tool", "name": "bash", "duration_ms": 40, "output": "ok"},
        {"type": "tool", "name": "bash", "duration_ms": 60, "error": "boom"},
    ]
    s = tracing.summarize(events)
    assert s["llm_calls"] == 1 and s["tool_calls"] == 2 and s["errors"] == 1
    assert s["total_tokens"] == 15
    assert s["by_tool"]["bash"] == {"calls": 2, "errors": 1, "ms": 100.0}


def test_print_trace_handles_missing_and_present(workspace):
    buf = io.StringIO()
    print_trace("nothing", Console(file=buf, width=120))
    assert "no trace yet" in buf.getvalue()
    p = tracing.trace_path("abc")
    h = tracing.TraceHandler(p)
    rid = uuid.uuid4()
    h._begin(rid, "read_file", "{}")
    h._emit(rid, "tool", output="x")
    buf = io.StringIO()
    print_trace("abc", Console(file=buf, width=120))
    assert "tool calls:  1" in buf.getvalue() and "read_file" in buf.getvalue()


def test_disable_switch(monkeypatch):
    monkeypatch.setenv("MINIPI_TRACE", "0")
    assert not tracing.enabled()
    monkeypatch.delenv("MINIPI_TRACE")
    assert tracing.enabled()
