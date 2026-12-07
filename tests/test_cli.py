"""Regression: run_turn must tolerate nodes that emit no update (None)."""
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from minipi.agent import build_graph
from minipi.cli import run_turn


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


def test_run_turn_handles_empty_compact_update():
    graph = build_graph(MemorySaver(), model=FakeLLM([AIMessage("hello")]))
    cfg = {"configurable": {"thread_id": "t"}}
    run_turn(graph, {"messages": [("user", "hi")]}, cfg)  # used to raise TypeError
    assert graph.get_state(cfg).values["messages"][-1].content == "hello"


import io

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from rich.console import Console

from minipi.cli import approval_text


class StreamingFake(GenericFakeChatModel):
    """Streams its reply token by token, like a real chat model."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_streamed_text_is_printed_exactly_once():
    model = StreamingFake(messages=iter([AIMessage("alpha beta gamma delta")]))
    graph = build_graph(MemorySaver(), model=model)
    buf = io.StringIO()
    run_turn(graph, {"messages": [("user", "hi")]},
             {"configurable": {"thread_id": "s"}}, out=Console(file=buf, width=200))
    assert buf.getvalue().count("alpha beta gamma delta") == 1


def test_edit_approval_shows_diff():
    text = approval_text({"tool": "edit_file", "args": {
        "path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}})
    assert "-x = 1" in text and "+x = 2" in text and "a.py" in text


def test_other_approval_shows_args():
    assert "ls" in approval_text({"tool": "bash", "args": {"command": "ls"}})
