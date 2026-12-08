"""Graph tests with a scripted fake model (no network, no API key)."""
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from minipi.agent import build_graph


class FakeModel:
    """Replays scripted AIMessages; mimics the bind_tools/invoke surface."""

    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


def tool_call(name, args, id_="1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_}])


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(script, resume=None):
    graph = build_graph(MemorySaver(), model=FakeModel(script))
    cfg = {"configurable": {"thread_id": "t"}}
    graph.invoke({"messages": [("user", "go")]}, cfg)
    state = graph.get_state(cfg)
    if resume is not None and state.interrupts:
        graph.invoke(Command(resume=resume), cfg)
        state = graph.get_state(cfg)
    return state


def test_safe_tool_needs_no_approval(workspace):
    (workspace / "f.txt").write_text("data")
    state = run([tool_call("read_file", {"path": "f.txt"}), AIMessage("done")])
    assert not state.interrupts
    assert state.values["messages"][-1].content == "done"


def test_write_pauses_for_approval(workspace):
    state = run([tool_call("write_file", {"path": "o.txt", "content": "x"}),
                 AIMessage("done")])
    assert state.interrupts
    assert state.interrupts[0].value["tool"] == "write_file"
    assert not (workspace / "o.txt").exists()  # nothing executed before approval


def test_approved_write_executes(workspace):
    run([tool_call("write_file", {"path": "o.txt", "content": "x"}),
         AIMessage("done")], resume=True)
    assert (workspace / "o.txt").read_text() == "x"


def test_denied_write_is_skipped(workspace):
    state = run([tool_call("write_file", {"path": "o.txt", "content": "x"}),
                 AIMessage("done")], resume=False)
    assert not (workspace / "o.txt").exists()
    tool_msgs = [m for m in state.values["messages"] if m.type == "tool"]
    assert "denied" in tool_msgs[0].content.lower()


def test_tool_error_is_reported_not_raised(workspace):
    state = run([tool_call("read_file", {"path": "missing.txt"}), AIMessage("done")])
    tool_msgs = [m for m in state.values["messages"] if m.type == "tool"]
    assert tool_msgs[0].content.startswith("Error")


def test_system_prompt_states_platform_and_shell():
    from minipi.agent import SYSTEM
    import platform
    assert platform.system() in SYSTEM.content
    assert "bash tool runs commands through" in SYSTEM.content


def test_system_prompt_encourages_exploring_not_asking():
    from minipi.agent import SYSTEM
    assert "explore it" in SYSTEM.content and "Do not ask the user which file" in SYSTEM.content
