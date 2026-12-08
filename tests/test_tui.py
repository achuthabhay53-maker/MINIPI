"""Headless tests for the Textual app using Textual's pilot (no terminal, no network)."""
import asyncio
import threading
import time

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from textual.widgets import Input, Markdown, ProgressBar, Static

from minipi.agent import build_graph
from minipi.tui import ApprovalScreen, MinipiApp, render_approval


class ScriptedLLM:
    """Non-streaming scripted model (invoke pops the next reply)."""

    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


class StreamingFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name, args, id_="1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id_}])


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def make_app(model):
    graph = build_graph(MemorySaver(), model=model)
    return MinipiApp(graph, build=lambda name=None: graph, trace=False, compact_tokens=1000)


async def send(pilot, text):
    for ch in text:
        await pilot.press("space" if ch == " " else ch)
    await pilot.press("enter")


async def wait_for(pilot, cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("timed out waiting for condition")
        await pilot.pause(0.05)


async def idle(pilot, app):
    await wait_for(pilot, lambda: not app.busy and not app.workers._workers)
    await pilot.pause(0.1)


def texts(app, cls):
    return [str(w.render()) if isinstance(w, Static) else w.source
            for w in app.query(f".{cls}")]


def run(coro):
    asyncio.run(coro)


def test_streamed_answer_appears_as_markdown():
    async def scenario():
        app = make_app(StreamingFake(messages=iter([AIMessage("hello **world** from minipi")])))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.2)
            assert any("Esc stops" in t for t in texts(app, "notice"))   # welcome hint
            await send(pilot, "hi")
            await idle(pilot, app)
            assert texts(app, "user") == ["hi"]
            assert any("hello **world** from minipi" in t for t in texts(app, "assistant"))
            assert app.query_one("#prompt", Input).value == ""
    run(scenario())


def test_tool_call_is_shown_and_logged(workspace):
    async def scenario():
        (workspace / "f.txt").write_text("file body")
        app = make_app(ScriptedLLM([tool_call("read_file", {"path": "f.txt"}),
                                    AIMessage("it says file body")]))
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "read f.txt")
            await idle(pilot, app)
            assert any("read_file" in t for t in texts(app, "tool-call"))
            assert any("file body" in t for t in texts(app, "tool-result"))
            assert any("it says file body" in t for t in texts(app, "assistant"))
    run(scenario())


def test_approval_dialog_allow_runs_the_tool(workspace):
    async def scenario():
        app = make_app(ScriptedLLM([tool_call("write_file", {"path": "o.txt", "content": "x"}),
                                    AIMessage("done")]))
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "write it")
            await wait_for(pilot, lambda: isinstance(app.screen, ApprovalScreen))
            assert not (workspace / "o.txt").exists()      # nothing runs before approval
            await pilot.press("y")
            await idle(pilot, app)
            assert (workspace / "o.txt").read_text() == "x"
    run(scenario())


def test_approval_dialog_deny_skips_the_tool(workspace):
    async def scenario():
        app = make_app(ScriptedLLM([tool_call("write_file", {"path": "o.txt", "content": "x"}),
                                    AIMessage("ok")]))
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "write it")
            await wait_for(pilot, lambda: isinstance(app.screen, ApprovalScreen))
            await pilot.press("n")
            await idle(pilot, app)
            assert not (workspace / "o.txt").exists()
    run(scenario())


def test_always_allows_second_call_without_dialog(workspace):
    async def scenario():
        app = make_app(ScriptedLLM([
            tool_call("write_file", {"path": "a.txt", "content": "1"}, "1"),
            tool_call("write_file", {"path": "b.txt", "content": "2"}, "2"),
            AIMessage("done")]))
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "go")
            await wait_for(pilot, lambda: isinstance(app.screen, ApprovalScreen))
            await pilot.press("a")
            await idle(pilot, app)
            assert (workspace / "a.txt").exists() and (workspace / "b.txt").exists()
            assert app.auto_allow == {"write_file"}
            assert "write_file" in str(app.query_one("#info", Static).render())
    run(scenario())


def test_slash_commands_new_clear_help_unknown():
    async def scenario():
        app = make_app(StreamingFake(messages=iter([AIMessage("hi there")])))
        async with app.run_test(size=(120, 40)) as pilot:
            first = app.thread
            await send(pilot, "/help")
            await pilot.pause(0.2)
            assert any("/resume" in t for t in texts(app, "notice"))
            await send(pilot, "/bogus")
            await pilot.pause(0.2)
            assert any("unknown command" in t for t in texts(app, "notice"))
            await send(pilot, "/new")
            await pilot.pause(0.2)
            assert app.thread != first
            assert any("new session" in t for t in texts(app, "notice"))
            assert not texts(app, "user")
    run(scenario())


def test_context_meter_updates_after_turn():
    async def scenario():
        app = make_app(StreamingFake(messages=iter([AIMessage("x " * 200)])))
        async with app.run_test(size=(120, 40)) as pilot:
            assert app.ctx_tokens == 0
            await send(pilot, "hello")
            await idle(pilot, app)
            assert app.ctx_tokens > 0
            assert app.query_one("#ctx", ProgressBar).progress == min(app.ctx_tokens, 1000)
    run(scenario())


def test_resume_replays_history():
    async def scenario():
        llm = StreamingFake(messages=iter([AIMessage("first answer")]))
        app = make_app(llm)
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "first question")
            await idle(pilot, app)
            thread = app.thread
            await send(pilot, "/new")
            await pilot.pause(0.2)
            assert not texts(app, "user")
            await send(pilot, f"/resume {thread}")
            await pilot.pause(0.3)
            assert texts(app, "user") == ["first question"]
            assert any("first answer" in t for t in texts(app, "assistant"))
    run(scenario())


def test_sidebar_toggles_with_f2():
    async def scenario():
        app = make_app(StreamingFake(messages=iter([AIMessage("ok")])))
        async with app.run_test(size=(120, 40)) as pilot:
            side = app.query_one("#sidebar")
            assert not side.has_class("hidden")
            await pilot.press("f2")
            assert side.has_class("hidden")
            await pilot.press("f2")
            assert not side.has_class("hidden")
    run(scenario())


def test_model_errors_are_shown_not_fatal():
    class Boom(ScriptedLLM):
        def invoke(self, messages):
            raise RuntimeError("quota exceeded")

    async def scenario():
        app = make_app(Boom([]))
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "hi")
            await idle(pilot, app)
            assert any("quota exceeded" in t for t in texts(app, "notice"))
            assert app.is_running                      # app survived
            assert app.query_one("#prompt", Input).placeholder.startswith("Message")
    run(scenario())


def test_render_approval_variants_do_not_crash():
    for req in ({"tool": "edit_file", "args": {"path": "a.py", "old_string": "x = 1\n",
                                                "new_string": "x = 2\n"}},
                {"tool": "bash", "args": {"command": "echo hi"}},
                {"tool": "write_file", "args": {"path": "a.py", "content": "\n".join(["l"] * 100)}},
                {"tool": "custom", "args": {"a": 1}}):
        assert render_approval(req) is not None


def test_escape_stops_a_running_turn_and_keeps_history_valid():
    release, started = threading.Event(), threading.Event()

    class SlowLLM(ScriptedLLM):
        def invoke(self, messages):
            started.set()
            release.wait(5)             # simulates a slow model call
            return super().invoke(messages)

    async def scenario():
        llm = SlowLLM([tool_call("list_files", {}), AIMessage("never reached")])
        app = make_app(llm)
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "go")
            await wait_for(pilot, started.is_set)
            await pilot.press("escape")
            release.set()
            await idle(pilot, app)
            assert any("stopped" in t for t in texts(app, "notice"))
            cfg = {"configurable": {"thread_id": app.thread}}
            last = app.graph.get_state(cfg).values["messages"][-1]
            assert last.type == "tool" and "Interrupted" in last.content   # no dangling call
            # and the session still works afterwards
            llm.script = [AIMessage("recovered")]
            await send(pilot, "again")
            await idle(pilot, app)
            assert any("recovered" in t for t in texts(app, "assistant"))
    run(scenario())


def test_quitting_at_an_approval_dialog_releases_the_worker_thread():
    """Regression: the worker used to wait forever for an answer, hanging the process."""
    app = make_app(ScriptedLLM([tool_call("write_file", {"path": "o.txt", "content": "x"}),
                                AIMessage("done")]))

    async def scenario():
        async with app.run_test(size=(120, 40)) as pilot:
            await send(pilot, "write it")
            await wait_for(pilot, lambda: isinstance(app.screen, ApprovalScreen))
            assert not app.turn_finished.is_set()       # worker is blocked on the dialog
            app.exit()                                  # user quits instead of answering
            await pilot.pause(0.1)
    run(scenario())
    assert app.turn_finished.wait(5), "worker thread is still stuck after the app exited"
