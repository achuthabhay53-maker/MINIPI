"""Run eval tasks against the agent: auto-approves tools, reports pass/fail + tokens."""
import argparse
import os
import tempfile
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from ..agent import build_graph
from .tasks import TASKS, Task

console = Console()


def run_task(task: Task, model_name: str | None = None, model=None,
             recursion_limit: int = 40) -> dict:
    """Run one task in a fresh temp workspace. Returns a result dict."""
    prev = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="minipi-eval-") as tmp:
        work = Path(tmp)
        for name, content in task.files.items():
            f = work / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content, encoding="utf-8")
        os.chdir(work)  # tools resolve the workspace from cwd
        graph = build_graph(MemorySaver(), model_name, model=model)
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())},
               "recursion_limit": recursion_limit}
        start, error = time.time(), None
        try:
            inp = {"messages": [("user", task.prompt)]}
            while True:
                graph.invoke(inp, cfg)
                if not graph.get_state(cfg).interrupts:
                    break
                inp = Command(resume=True)  # eval mode: auto-approve
        except Exception as e:  # recursion limit, API errors, ...
            error = f"{type(e).__name__}: {e}"[:200]
        messages = graph.get_state(cfg).values.get("messages", [])
        try:
            passed = error is None and bool(task.check(work))
        except Exception as e:
            passed, error = False, f"check failed: {e}"[:200]
        os.chdir(prev)
    tokens = sum((getattr(m, "usage_metadata", None) or {}).get("total_tokens", 0)
                 for m in messages)
    tool_calls = sum(len(getattr(m, "tool_calls", []) or []) for m in messages)
    return {"name": task.name, "passed": passed, "tokens": tokens,
            "tool_calls": tool_calls, "seconds": time.time() - start, "error": error}


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(prog="minipi-eval")
    ap.add_argument("--model", help="model name (default: MINIPI_MODEL)")
    ap.add_argument("--task", action="append", help="run only this task (repeatable)")
    args = ap.parse_args()
    tasks = [t for t in TASKS if not args.task or t.name in args.task]

    results = []
    for t in tasks:
        console.print(f"[dim]running {t.name}...[/]")
        results.append(run_task(t, args.model))

    table = Table(title="minipi evals")
    for col in ("task", "result", "tool calls", "tokens", "time (s)", "error"):
        table.add_column(col)
    for r in results:
        table.add_row(r["name"], "[green]PASS[/]" if r["passed"] else "[red]FAIL[/]",
                      str(r["tool_calls"]), str(r["tokens"]), f"{r['seconds']:.1f}",
                      r["error"] or "")
    console.print(table)
    n = sum(r["passed"] for r in results)
    console.print(f"[bold]{n}/{len(results)} passed[/]  "
                  f"total tokens: {sum(r['tokens'] for r in results)}")
    raise SystemExit(0 if n == len(results) else 1)


if __name__ == "__main__":
    main()
