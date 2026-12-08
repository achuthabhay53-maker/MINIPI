"""Tests for the shared, UI-agnostic turn driver (used by both front ends)."""
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from minipi.agent import build_graph
from minipi.turn import TurnCancelled, drive_turn, repair_dangling, resolve_approval


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


class RecordingUI:
    """Records every call; answers approvals from a script."""

    def __init__(self, approvals=()):
        self.events, self.approvals = [], list(approvals)
        self.finished = 0

    def _rec(self, *e):
        self.events.append(e)

    def thinking(self): self._rec("thinking")
    def token(self, text): self._rec("token", text)
    def end_message(self): self._rec("end")
    def message(self, text): self._rec("message", text)
    def tool_call(self, name, args): self._rec("tool_call", name)
    def tool_result(self, name, content): self._rec("tool_result", name, content)
    def notice(self, text): self._rec("notice", text)
    def approve(self, req): self._rec("approve", req["tool"]); return self.approvals.pop(0)

    cancel_flag = False

    def cancelled(self):
        return self.cancel_flag

    def finish(self): self.finished += 1

    def kinds(self):
        return [e[0] for e in self.events]


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def call(name, args, id_="1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id_}])


def run(script, ui, auto_allow=None):
    graph = build_graph(MemorySaver(), model=FakeLLM(script))
    cfg = {"configurable": {"thread_id": "t"}}
    drive_turn(graph, {"messages": [("user", "go")]}, cfg, ui, auto_allow)
    return graph, cfg


def test_plain_answer_is_delivered_once():
    ui = RecordingUI()
    run([AIMessage("hello")], ui)
    shown = [e[1] for e in ui.events if e[0] in ("token", "message")]
    assert "".join(shown) == "hello"          # via tokens or the fallback, never both
    assert ui.kinds()[0] == "thinking" and ui.kinds()[-1] == "end" and ui.finished == 1


def test_tool_round_trip_events(workspace):
    (workspace / "f.txt").write_text("body")
    ui = RecordingUI()
    run([call("read_file", {"path": "f.txt"}), AIMessage("done")], ui)
    kinds = ui.kinds()
    assert kinds.index("tool_call") < kinds.index("tool_result") < len(kinds) - 1
    assert ("tool_result", "read_file", "body") in ui.events
    assert "".join(e[1] for e in ui.events if e[0] in ("token", "message")) == "done"


def test_approval_flow_and_finish_called_once(workspace):
    ui = RecordingUI(approvals=["yes"])
    run([call("write_file", {"path": "a.txt", "content": "x"}), AIMessage("ok")], ui)
    assert ("approve", "write_file") in ui.events
    assert (workspace / "a.txt").exists() and ui.finished == 1


def test_denied_write_does_nothing(workspace):
    ui = RecordingUI(approvals=["no"])
    run([call("write_file", {"path": "a.txt", "content": "x"}), AIMessage("ok")], ui)
    assert not (workspace / "a.txt").exists()


def test_always_remembers_and_skips_second_prompt(workspace):
    ui, allow = RecordingUI(approvals=["always"]), set()
    run([call("write_file", {"path": "a.txt", "content": "1"}, "1"),
         call("write_file", {"path": "b.txt", "content": "2"}, "2"),
         AIMessage("ok")], ui, allow)
    assert ui.kinds().count("approve") == 1
    assert allow == {"write_file"} and (workspace / "b.txt").exists()
    assert any(e[0] == "notice" and "auto-approved" in e[1] for e in ui.events)


def test_cancel_raises_and_still_finishes():
    ui = RecordingUI()

    class CancelDuringModelCall(FakeLLM):
        def invoke(self, messages):          # the user presses Esc while the model works
            ui.cancel_flag = True
            return super().invoke(messages)

    graph = build_graph(MemorySaver(),
                        model=CancelDuringModelCall([call("list_files", {}), AIMessage("x")]))
    cfg = {"configurable": {"thread_id": "t"}}
    with pytest.raises(TurnCancelled):
        drive_turn(graph, {"messages": [("user", "go")]}, cfg, ui)
    assert ui.finished == 1
    assert repair_dangling(graph, cfg) is True      # the unanswered tool call gets closed


def test_resolve_approval_unknown_answer_is_denial():
    assert resolve_approval(RecordingUI(approvals=["maybe"]), {"tool": "bash"}, set()) is False
