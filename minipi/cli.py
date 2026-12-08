"""Terminal UI: chat loop with streaming, approvals, history, completion, status bar."""
import os
import sqlite3
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from . import tracing
from .agent import build_graph, make_model
from .compaction import compact_state, estimate_tokens
from .plugins import GLOBAL_DIR, load_extensions, project_dir
from .tools import TOOLS
from .turn import approval_text, drive_turn, repair_dangling, resolve_approval
from .ui import StreamView, make_reader

BUILTIN_COMMANDS = {
    "new": "start a new session", "resume": "resume <id>: switch to a session",
    "compact": "summarize older history now", "extensions": "list loaded extensions",
    "model": "model <name>: switch model (keeps session)",
    "trace": "show model/tool call stats for this session", "help": "show commands",
    "exit": "quit",
}

console = Console()


class RichTurnUI:
    """TurnUI for the line-based CLI: spinner, live Markdown, Rich panels."""

    def __init__(self, out: Console):
        self.out = out
        self.view = StreamView(out)

    def thinking(self):
        self.view.thinking()

    def token(self, text):
        self.view.token(text)

    def end_message(self):
        self.view.end_message()

    def message(self, text):
        self.view.print(Markdown(text))

    def tool_call(self, name, args):
        self.view.print(f"[cyan]-> {name}[/] {args}")

    def tool_result(self, name, content):
        self.view.print(f"[dim]{content[:300]}[/]")

    def notice(self, text):
        self.view.print(f"[dim]{text}[/]")

    def approve(self, req):
        self.view.close()
        self.out.print(Panel(approval_text(req), title="Approve?", border_style="yellow"))
        # parentheses, not square brackets: Rich would read [y] as a markup tag
        answer = self.out.input("[yellow]Allow? (y)es / (n)o / (a)lways for "
                                f"{req['tool']} this session: [/]").strip().lower()
        return "always" if answer.startswith("a") else "yes" if answer.startswith("y") else "no"

    def cancelled(self):
        return False

    def finish(self):
        self.view.close()


def ask_approval(out: Console, req: dict, auto_allow: set[str]) -> bool:
    """Prompt y / n / a(lways this session). Returns the decision."""
    return resolve_approval(RichTurnUI(out), req, auto_allow)


def run_turn(graph, inp, config, out: Console | None = None,
             auto_allow: set[str] | None = None):
    """Stream one turn (live Markdown as tokens arrive); handle approval interrupts."""
    drive_turn(graph, inp, config, RichTurnUI(out or console), auto_allow)


def print_trace(thread: str, out: Console | None = None):
    """Summarize this session's trace: totals, then per-tool stats."""
    out = out or console
    path = tracing.trace_path(thread)
    events = tracing.load_events(path)
    if not events:
        out.print("no trace yet" if tracing.enabled() else "tracing is off (MINIPI_TRACE=0)")
        return
    s = tracing.summarize(events)
    out.print(f"[bold]trace[/] {path}")
    out.print(f"  model calls: {s['llm_calls']}  ({s['llm_ms'] / 1000:.1f}s)   "
              f"tokens: {s['input_tokens']} in / {s['output_tokens']} out "
              f"({s['total_tokens']} total)")
    out.print(f"  tool calls:  {s['tool_calls']}  ({s['tool_ms'] / 1000:.1f}s)   "
              f"errors: {s['errors']}")
    for name, row in sorted(s["by_tool"].items()):
        err = f", [red]{row['errors']} failed[/]" if row["errors"] else ""
        out.print(f"    {name}: {row['calls']} calls, {row['ms']:.0f} ms{err}")


def main():
    load_dotenv()
    db = Path.home() / ".minipi" / "sessions.db"
    db.parent.mkdir(exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    dirs = [GLOBAL_DIR]
    proj = project_dir()
    if proj.is_dir() and any(proj.glob("*.py")):
        # extensions are arbitrary code, so project-local ones need consent
        ans = console.input(f"[yellow]Load project extensions from {proj}? (y/n) [/]")
        if ans.strip().lower().startswith("y"):
            dirs.append(proj)
    registry = load_extensions(dirs, reserved_tools={t.name for t in TOOLS})
    for path, err in registry.errors.items():
        console.print(f"[red]extension failed:[/] {path}: {err}")

    model_name = None
    graph = build_graph(saver, registry=registry)
    thread = str(uuid.uuid4())[:8]
    auto_allow: set[str] = set()   # tools the user chose to always allow this session
    ctx_tokens = 0                 # rough size of the current history, for the status bar

    def commands() -> dict[str, str]:
        return {**BUILTIN_COMMANDS, **{n: c.help for n, c in registry.commands.items()}}

    def toolbar() -> str:
        model = model_name or os.getenv("MINIPI_MODEL", "gemini-2.5-flash")
        allowed = f" | always-allow: {','.join(sorted(auto_allow))}" if auto_allow else ""
        return (f" {model} | session {thread} | ctx ~{ctx_tokens} tok{allowed} | "
                f"{Path.cwd().name} | Enter send, Alt+Enter newline, /help ")

    read_line = make_reader(commands, toolbar)
    console.print(f"[bold]minipi[/] session [green]{thread}[/]  "
                  "(/help for commands, Tab completes, Alt+Enter for a new line)")

    while True:
        try:
            text = read_line().strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/help":
            for n, h in BUILTIN_COMMANDS.items():
                console.print(f"  /{n}  [dim]{h}[/]")
            for n, c in registry.commands.items():
                console.print(f"  /{n}  [dim]{c.help} (extension)[/]")
            continue
        if text == "/extensions":
            for path in registry.loaded:
                console.print(f"  [green]ok[/] {path}")
            for t in registry.tools:
                flag = " [yellow](needs approval)[/]" if t.name in registry.dangerous else ""
                console.print(f"  tool {t.name}{flag}")
            if not registry.loaded and not registry.errors:
                console.print(f"  none. Put .py files in {GLOBAL_DIR}")
            continue
        if text.startswith("/") and text[1:].split(maxsplit=1)[0] in registry.commands:
            name, _, arg = text[1:].partition(" ")
            try:
                result = registry.commands[name].fn(arg.strip())
            except Exception as e:
                result = f"[red]command failed:[/] {e}"
            if result:
                console.print(result)
            continue
        if text.startswith("/model"):
            name = text[6:].strip()
            if not name:
                console.print(f"model: {model_name or os.getenv('MINIPI_MODEL', 'gemini-2.5-flash')}")
            else:
                try:
                    graph = build_graph(saver, model_name=name, registry=registry)
                    model_name = name
                    console.print(f"switched to {name}")
                except Exception as e:
                    console.print(f"[red]could not switch:[/] {e}")
            continue
        if text == "/new":
            thread = str(uuid.uuid4())[:8]
            auto_allow.clear()
            ctx_tokens = 0
            console.print(f"new session {thread}")
            continue
        if text.startswith("/resume "):
            thread = text.split(maxsplit=1)[1]
            auto_allow.clear()
            console.print(f"resumed {thread}")
            continue
        if text == "/trace":
            print_trace(thread)
            continue

        config = {"configurable": {"thread_id": thread}}
        if tracing.enabled():
            config["callbacks"] = [tracing.TraceHandler(tracing.trace_path(thread))]
        if text == "/compact":
            values = graph.get_state(config).values
            msgs = values.get("messages", [])
            upd = compact_state(make_model(), msgs, values.get("summary", ""),
                                threshold=0, force=True)
            if upd is None:
                console.print("nothing to compact yet")
            else:
                graph.update_state(config, upd, as_node="compact")
                after = graph.get_state(config).values["messages"]
                ctx_tokens = estimate_tokens(after)
                console.print(f"compacted: ~{estimate_tokens(msgs)} -> "
                              f"~{ctx_tokens} tokens (+ summary)")
            continue

        if repair_dangling(graph, config):
            console.print("[dim]closed an unfinished tool call from a previous interruption[/]")
        try:
            run_turn(graph, {"messages": [("user", text)]}, config, auto_allow=auto_allow)
        except KeyboardInterrupt:
            console.print("\n[yellow]interrupted[/]")
            repair_dangling(graph, config)
        msgs = graph.get_state(config).values.get("messages", [])
        ctx_tokens = estimate_tokens(msgs)


if __name__ == "__main__":
    main()
