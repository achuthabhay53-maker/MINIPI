"""Plain terminal mode and the separate-window launcher."""
import subprocess

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from minipi import launch
from minipi.agent import build_graph
from minipi.cli import PlainTurnUI
from minipi.turn import drive_turn


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def call(name, args, id_="1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id_}])


def run_plain(script, answers=()):
    out, answers = [], list(answers)
    ui = PlainTurnUI(write=out.append, read=lambda prompt: (out.append(prompt), answers.pop(0))[1])
    graph = build_graph(MemorySaver(), model=FakeLLM(script))
    drive_turn(graph, {"messages": [("user", "go")]}, {"configurable": {"thread_id": "t"}}, ui)
    return "".join(out)


def test_plain_output_has_no_escape_codes_or_boxes(workspace):
    (workspace / "f.txt").write_text("hello")
    text = run_plain([call("read_file", {"path": "f.txt"}), AIMessage("It says **hello**.")])
    assert "\x1b" not in text                      # no ANSI colors/cursor codes
    assert not any(c in text for c in "╭╮│─┏┃")    # no box drawing
    assert "-> read_file f.txt" in text and "read_file f.txt: 1 lines read" in text
    assert text.count("It says hello.") == 1       # plain text (** stripped), printed once
    assert text.endswith("\n")


def test_plain_approval_is_a_simple_question(workspace):
    text = run_plain([call("write_file", {"path": "a.txt", "content": "x"}), AIMessage("ok")],
                     answers=["y"])
    assert "Allow write_file? (y = yes, n = no, a = always this session)" in text
    assert (workspace / "a.txt").read_text() == "x"


def test_plain_denial(workspace):
    run_plain([call("write_file", {"path": "a.txt", "content": "x"}), AIMessage("ok")],
              answers=["n"])
    assert not (workspace / "a.txt").exists()


def test_long_tool_output_is_trimmed_and_labelled():
    out = []
    ui = PlainTurnUI(write=out.append)
    ui.tool_call("bash", {"command": "dir"})
    ui.tool_result("bash", "\n".join(f"line {i}" for i in range(50)))
    text = "".join(out)
    assert "   bash: dir:" in text
    assert "line 4" in text and "line 5\n" not in text and "(45 more lines)" in text


def test_parallel_results_are_matched_to_their_calls():
    out = []
    ui = PlainTurnUI(write=out.append)
    ui.tool_call("read_file", {"path": "a.py"})
    ui.tool_call("read_file", {"path": "b.py"})
    ui.tool_result("read_file", "x\ny\nz")
    ui.tool_result("read_file", "only one")
    text = "".join(out)
    assert "read_file a.py: 3 lines read" in text and "read_file b.py: 1 lines read" in text
    assert "x\n" not in text                      # file contents are not dumped


def test_write_approval_shows_real_code_once(workspace):
    code = "def f():\n    return 1\n"
    text = run_plain([call("write_file", {"path": "f.py", "content": code}), AIMessage("ok")],
                     answers=["y"])
    assert "    def f():" in text and "        return 1" in text    # real lines
    assert "{'path'" not in text and "\\n" not in text              # no raw dict or \n escapes
    assert text.count("write_file f.py") == 1


def test_bash_approval_shows_the_command():
    out = []
    ui = PlainTurnUI(write=out.append, read=lambda p: "n")
    assert ui.approve({"tool": "bash", "args": {"command": "pip install pypdf"}}) == "no"
    assert "run command: pip install pypdf" in "".join(out)


def test_blank_line_after_each_turn():
    text = run_plain([AIMessage("hello")])
    assert text.endswith("hello\n\n")


def test_system_prompt_has_cwd_style_and_capability_note(workspace):
    seen = []

    class Capture(FakeLLM):
        def invoke(self, messages):
            seen.append(messages[0].content)
            return super().invoke(messages)

    from minipi.agent import PLAIN_STYLE
    graph = build_graph(MemorySaver(), model=Capture([AIMessage("ok")]), extra_prompt=PLAIN_STYLE)
    graph.invoke({"messages": [("user", "hi")]}, {"configurable": {"thread_id": "t"}})
    system = seen[0]
    assert f"Working directory: {workspace}" in system
    assert "raw text, not Markdown" in system
    assert "pypdf" in system                          # can write code that needs packages


def test_describe_call_and_write_preview():
    from minipi.turn import approval_text, describe_call
    assert describe_call("read_file", {"path": "a.py"}) == "read_file a.py"
    assert describe_call("bash", {"command": "dir"}) == "bash: dir"
    assert describe_call("list_files", {}) == "list_files **/*"
    long = approval_text({"tool": "write_file",
                          "args": {"path": "x.py", "content": "\n".join(["l"] * 30)}})
    assert long.startswith("write_file x.py (30 lines)") and "(10 more lines)" in long


# ---- launcher ----

def test_windows_command_runs_plain_cli_with_error_hold():
    cmd = launch.build_command("win32", "C:/py/python.exe", "C:/proj", [])
    assert cmd == ["C:/py/python.exe", "-m", "minipi.cli", "--plain", "--hold-on-error"]


def test_fancy_flag_switches_off_plain():
    cmd = launch.build_command("win32", "py", "x", ["--fancy"])
    assert "--plain" not in cmd and "--fancy" not in cmd


def test_macos_command_uses_terminal_app_in_the_right_folder():
    cmd = launch.build_command("darwin", "/usr/bin/python3", "/Users/me/my proj", [])
    assert cmd[0] == "osascript"
    assert "my proj" in cmd[2] and "minipi.cli" in cmd[2] and "Terminal" in cmd[2]


def test_linux_picks_first_available_terminal():
    which = lambda name: "/usr/bin/" + name if name == "konsole" else None
    cmd = launch.build_command("linux", "python3", "/p", [], which=which)
    assert cmd[:2] == ["konsole", "-e"] and cmd[2] == "python3"


def test_linux_without_terminal_raises():
    with pytest.raises(RuntimeError):
        launch.build_command("linux", "python3", "/p", [], which=lambda n: None)


def test_launch_opens_new_console_on_windows(monkeypatch, workspace):
    seen = {}
    monkeypatch.setattr(launch.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_CONSOLE", 16, raising=False)
    launch.launch([], popen=lambda cmd, **kw: seen.update(cmd=cmd, **kw))
    assert seen["creationflags"] == 16
    assert seen["cwd"] == str(workspace)


def test_markdown_marks_are_stripped_even_across_tokens():
    out = []
    ui = PlainTurnUI(write=out.append)
    for piece in ["Use `py", "pdf` and *", "*bold*", "* text, 2 * 3 = 6*"]:
        ui.token(piece)
    ui.end_message()
    assert "".join(out) == "Use pypdf and bold text, 2 * 3 = 6*\n"


def test_message_fallback_is_cleaned_too():
    out = []
    ui = PlainTurnUI(write=out.append)
    ui.message("run `python x.py` **now**")
    assert "".join(out) == "run python x.py now\n"
