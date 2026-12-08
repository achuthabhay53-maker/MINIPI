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
    assert "-> read_file" in text and "   hello" in text
    assert text.count("It says **hello**.") == 1   # raw text, printed once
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


def test_long_tool_output_is_trimmed(workspace):
    (workspace / "big.txt").write_text("\n".join(f"line {i}" for i in range(50)))
    text = run_plain([call("read_file", {"path": "big.txt"}), AIMessage("done")])
    assert "line 4" in text and "line 5\n" not in text and "(45 more lines)" in text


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
