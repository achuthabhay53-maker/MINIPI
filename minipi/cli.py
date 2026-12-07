"""Terminal UI: chat loop with streaming updates and approval prompts."""
import sqlite3
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .agent import build_graph, make_model
from .compaction import compact_state, estimate_tokens

console = Console()


def run_turn(graph, inp, config):
    """Stream one turn; handle approval interrupts until the graph finishes."""
    while True:
        interrupted = None
        for chunk in graph.stream(inp, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupted = update[0].value
                    continue
                for m in update["messages"]:
                    if node == "agent":
                        for c in m.tool_calls:
                            console.print(f"[cyan]-> {c['name']}[/] {c['args']}")
                        if m.text():
                            console.print(Markdown(m.text()))
                    else:
                        console.print(f"[dim]{str(m.content)[:300]}[/]")
        if not interrupted:
            return
        console.print(Panel(f"{interrupted['tool']}\n{interrupted['args']}",
                            title="Approve?", border_style="yellow"))
        ok = console.input("[yellow]Allow? (y/n) [/]").strip().lower().startswith("y")
        inp = Command(resume=ok)


def main():
    load_dotenv()
    db = Path.home() / ".minipi" / "sessions.db"
    db.parent.mkdir(exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    graph = build_graph(saver)
    thread = str(uuid.uuid4())[:8]
    console.print(f"[bold]minipi[/] session [green]{thread}[/]  "
                  "(/new, /resume <id>, /compact, /exit)")
    while True:
        try:
            text = console.input("[bold magenta]> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/new":
            thread = str(uuid.uuid4())[:8]
            console.print(f"new session {thread}")
            continue
        if text.startswith("/resume "):
            thread = text.split(maxsplit=1)[1]
            console.print(f"resumed {thread}")
            continue
        config = {"configurable": {"thread_id": thread}}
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
                console.print(f"compacted: ~{estimate_tokens(msgs)} -> "
                              f"~{estimate_tokens(after)} tokens (+ summary)")
            continue
        run_turn(graph, {"messages": [("user", text)]}, config)


if __name__ == "__main__":
    main()
