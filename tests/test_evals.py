"""Check that the eval harness and task checkers work, using a scripted 'perfect' model."""
from langchain_core.messages import AIMessage

from minipi.evals.runner import run_task
from minipi.evals.tasks import TASKS, Task


class ScriptedModel:
    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.script.pop(0)


def call(name, args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def test_task_names_unique():
    names = [t.name for t in TASKS]
    assert len(names) == len(set(names))


def test_checker_fails_on_untouched_workspace(tmp_path):
    for t in TASKS:
        for name, content in t.files.items():
            f = tmp_path / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
        assert not t.check(tmp_path), f"{t.name} passes without doing anything"


def test_run_task_pass_and_fail():
    task = next(t for t in TASKS if t.name == "hello_script")
    good = ScriptedModel([
        call("write_file", {"path": "hello.py", "content": "print('Hello, minipi')"}),
        AIMessage("done")])
    assert run_task(task, model=good)["passed"] is True
    bad = ScriptedModel([AIMessage("I did nothing")])
    assert run_task(task, model=bad)["passed"] is False


def test_run_task_reports_check_exception():
    boom = Task("boom", "x", check=lambda d: 1 / 0)
    r = run_task(boom, model=ScriptedModel([AIMessage("ok")]))
    assert r["passed"] is False and "check failed" in r["error"]
