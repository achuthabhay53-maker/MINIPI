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
