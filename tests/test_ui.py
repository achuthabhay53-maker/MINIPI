import io

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from prompt_toolkit.document import Document
from rich.console import Console

from minipi.agent import build_graph
from minipi.cli import ask_approval, repair_dangling, run_turn
from minipi.ui import SlashCompleter, StreamView


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


class ScriptedConsole(Console):
    """Console whose input() returns scripted answers (and records the prompts)."""

    def __init__(self, answers):
        super().__init__(file=io.StringIO(), width=120)
        self.answers = list(answers)
        self.asked = 0
        self.prompts = []

    def input(self, prompt="", **kwargs):
        self.asked += 1
        self.prompts.append(prompt)
        return self.answers.pop(0)


def write_call(path, id_):
    return AIMessage("", tool_calls=[
        {"name": "write_file", "args": {"path": path, "content": "x"}, "id": id_}])


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


REQ = {"tool": "bash", "args": {"command": "ls"}}


# ---- approval choices ----

@pytest.mark.parametrize("answer,expected", [("y", True), ("yes", True), ("n", False),
                                             ("", False), ("whatever", False)])
def test_ask_approval_yes_no(answer, expected):
    assert ask_approval(ScriptedConsole([answer]), REQ, set()) is expected


def test_prompt_shows_all_three_choices_after_markup_rendering():
    """Regression: '[y]es' was parsed as a Rich tag and rendered as 'es'."""
    from rich.text import Text
    out = ScriptedConsole(["n"])
    ask_approval(out, REQ, set())
    rendered = Text.from_markup(out.prompts[0]).plain
    assert "(y)es" in rendered and "(n)o" in rendered and "(a)lways" in rendered


def test_always_allows_tool_for_rest_of_session():
    allow, out = set(), ScriptedConsole(["a"])
    assert ask_approval(out, REQ, allow) is True
    assert allow == {"bash"}
    assert ask_approval(out, REQ, allow) is True   # no second prompt needed
    assert out.asked == 1


def test_always_is_per_tool():
    allow = {"bash"}
    out = ScriptedConsole(["n"])
    assert ask_approval(out, {"tool": "write_file", "args": {}}, allow) is False
    assert out.asked == 1


def test_run_turn_with_always_asks_only_once(workspace):
    llm = FakeLLM([write_call("a.txt", "1"), write_call("b.txt", "2"), AIMessage("done")])
    graph = build_graph(MemorySaver(), model=llm)
    out = ScriptedConsole(["a"])
    run_turn(graph, {"messages": [("user", "go")]},
             {"configurable": {"thread_id": "t"}}, out=out, auto_allow=set())
    assert out.asked == 1
    assert (workspace / "a.txt").exists() and (workspace / "b.txt").exists()


def test_run_turn_denial_blocks_write(workspace):
    llm = FakeLLM([write_call("a.txt", "1"), AIMessage("ok")])
    graph = build_graph(MemorySaver(), model=llm)
    run_turn(graph, {"messages": [("user", "go")]},
             {"configurable": {"thread_id": "t"}}, out=ScriptedConsole(["n"]))
    assert not (workspace / "a.txt").exists()


# ---- recovery after Ctrl+C / abandoned approval ----

def test_repair_dangling_keeps_history_valid():
    llm = FakeLLM([write_call("a.txt", "1"), AIMessage("fresh answer")])
    graph = build_graph(MemorySaver(), model=llm)
    cfg = {"configurable": {"thread_id": "t"}}
    graph.invoke({"messages": [("user", "go")]}, cfg)       # paused at approval
    assert repair_dangling(graph, cfg) is True
    msgs = graph.get_state(cfg).values["messages"]
    assert msgs[-1].type == "tool" and "Interrupted" in msgs[-1].content
    assert repair_dangling(graph, cfg) is False             # idempotent
    graph.invoke({"messages": [("user", "next")]}, cfg)     # conversation continues
    assert graph.get_state(cfg).values["messages"][-1].content == "fresh answer"


def test_repair_dangling_noop_on_clean_history():
    graph = build_graph(MemorySaver(), model=FakeLLM([AIMessage("hi")]))
    cfg = {"configurable": {"thread_id": "t"}}
    assert repair_dangling(graph, cfg) is False             # empty session
    graph.invoke({"messages": [("user", "x")]}, cfg)
    assert repair_dangling(graph, cfg) is False             # ends with a normal answer


# ---- completion ----

def completions(text, cmds):
    comp = SlashCompleter(lambda: cmds)
    return [c.text for c in comp.get_completions(Document(text), None)]


CMDS = {"compact": "x", "help": "y", "gs": "ext"}


def test_slash_completion():
    assert completions("/co", CMDS) == ["/compact"]
    assert completions("/", CMDS) == ["/compact", "/gs", "/help"]   # includes extensions


def test_no_completion_for_normal_text_or_after_space():
    assert completions("hello", CMDS) == []
    assert completions("/compact now", CMDS) == []


# ---- live region handoff ----

def test_stream_view_handles_spinner_and_live_handoffs():
    out = Console(file=io.StringIO(), width=80)
    v = StreamView(out)
    v.thinking()
    v.thinking()                    # second call must not start a second live display
    v.token("# Title\n")
    v.token("some **bold** text")
    v.thinking()                    # ignored while text is streaming (one live at a time)
    v.end_message()
    v.thinking()
    v.print("tool output")          # stops spinner before printing
    v.close()
    text = out.file.getvalue()
    assert "Title" in text and "bold" in text and "tool output" in text
    assert v.streamed is True
