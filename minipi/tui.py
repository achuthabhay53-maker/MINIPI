"""Full-screen terminal app (Textual): chat pane, sidebar, modal approvals.

Run with `minipi-tui`. The agent loop runs in a worker thread (via the shared
`turn.drive_turn`) and talks to the screen through TextualTurnUI.
"""
import os
import queue
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from rich.console import Group
from rich.syntax import Syntax
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.suggester import SuggestFromList
from textual.widgets import Button, Footer, Header, Input, Markdown, ProgressBar, RichLog, Static

from . import tracing
from .agent import DEFAULT_COMPACT_TOKENS
from .compaction import compact_state, estimate_tokens
from .turn import TurnCancelled, approval_text, drive_turn, repair_dangling

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
COMMANDS = {
    "new": "start a new session", "resume": "resume <id>: switch to a session",
    "model": "model <name>: switch model", "compact": "summarize older history now",
    "trace": "show model/tool call stats", "extensions": "list loaded extensions",
    "clear": "clear the screen (history is kept)", "help": "show commands",
    "exit": "quit",
}


def render_approval(req: dict):
    """Rich renderable for the approval dialog: diff for edits, highlighted code otherwise."""
    tool, args = req["tool"], req["args"]
    if tool == "edit_file":
        body = approval_text(req).split("\n", 1)
        diff = body[1] if len(body) > 1 else ""
        return Group(Text(f"edit_file  {args.get('path')}", style="bold"),
                     Syntax(diff, "diff", theme="ansi_dark", word_wrap=True))
    if tool == "bash":
        return Group(Text("run shell command", style="bold"),
                     Syntax(str(args.get("command", "")), "bash", theme="ansi_dark",
                            word_wrap=True))
    if tool == "write_file":
        content = str(args.get("content", ""))
        lines = content.split("\n")
        shown = "\n".join(lines[:30]) + (f"\n... ({len(lines) - 30} more lines)"
                                         if len(lines) > 30 else "")
        lexer = Syntax.guess_lexer(str(args.get("path", "")), content)
        return Group(Text(f"write_file  {args.get('path')}", style="bold"),
                     Syntax(shown, lexer, theme="ansi_dark", word_wrap=True))
    return Text(approval_text(req))


class ApprovalScreen(ModalScreen[str]):
    """Modal dialog. Dismisses with 'yes', 'always' or 'no'."""

    BINDINGS = [
        Binding("y", "choose('yes')", "Allow"),
        Binding("a", "choose('always')", "Always (this session)"),
        Binding("n,escape", "choose('no')", "Deny"),
    ]
    DEFAULT_CSS = """
    ApprovalScreen { align: center middle; }
    #dialog { width: 80%; max-width: 100; height: auto; max-height: 85%;
              border: thick $warning; background: $surface; padding: 1 2; }
    #dialog-title { text-style: bold; color: $warning; margin-bottom: 1; }
    #detail { height: auto; max-height: 24; overflow-y: auto; margin-bottom: 1; }
    #buttons { height: auto; align: center middle; }
    #buttons Button { margin: 0 1; }
    """

    def __init__(self, req: dict):
        super().__init__()
        self.req = req

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(f"Approve {self.req['tool']}?", id="dialog-title")
            yield Static(render_approval(self.req), id="detail")
            with Horizontal(id="buttons"):
                yield Button("Allow (y)", variant="success", id="yes")
                yield Button(f"Always for {self.req['tool']} (a)", variant="warning", id="always")
                yield Button("Deny (n)", variant="error", id="no")

    def action_choose(self, choice: str) -> None:
        self.dismiss(choice)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id)


class TextualTurnUI:
    """TurnUI implementation. Runs in the worker thread; every screen change is
    marshalled to the UI thread with call_from_thread."""

    FLUSH_EVERY = 0.05  # seconds between Markdown re-renders while streaming

    def __init__(self, app: "MinipiApp"):
        self.app = app
        self.buf = ""
        self.widget = None
        self._last = 0.0

    def _call(self, fn, *args):
        if self.app.cancel_event.is_set() and not self.app.is_running:
            raise TurnCancelled()  # the app is shutting down: unwind the turn quietly
        return self.app.call_from_thread(fn, *args)

    def thinking(self):
        self._call(self.app.set_busy, "thinking")

    def token(self, text):
        if self.widget is None:
            self.widget = self._call(self.app.new_assistant)
            self.buf = ""
        self.buf += text
        now = time.monotonic()
        if now - self._last >= self.FLUSH_EVERY:
            self._flush()

    def _flush(self):
        if self.widget is not None:
            self._call(self.app.set_assistant_text, self.widget, self.buf)
            self._last = time.monotonic()

    def end_message(self):
        if self.widget is not None:
            self._flush()
            self.widget, self.buf = None, ""

    def message(self, text):
        self.end_message()
        widget = self._call(self.app.new_assistant)
        self._call(self.app.set_assistant_text, widget, text)

    def tool_call(self, name, args):
        self._call(self.app.add_tool_call, name, args)

    def tool_result(self, name, content):
        self._call(self.app.add_tool_result, name, content)

    def notice(self, text):
        self._call(self.app.add_notice, text)

    def approve(self, req):
        answer: queue.Queue = queue.Queue()
        self._call(self.app.show_approval, req, answer.put)
        while True:
            try:
                return answer.get(timeout=0.2)
            except queue.Empty:
                if self.cancelled():
                    return "no"

    def cancelled(self):
        return self.app.cancel_event.is_set()

    def finish(self):
        self.end_message()


class MinipiApp(App):
    TITLE = "minipi"
    CSS = """
    #body { height: 1fr; }
    #main { width: 1fr; }
    #chat { height: 1fr; padding: 0 1; scrollbar-size-vertical: 1; }
    #status { height: 1; padding: 0 2; color: $warning; }
    #prompt { margin: 0 1; }
    #sidebar { width: 36; border-left: tall $primary 40%; padding: 0 1;
               background: $panel; }
    #sidebar.hidden { display: none; }
    .side-title { text-style: bold; color: $accent; margin-top: 1; }
    .user { background: $primary 20%; margin: 1 0 0 0; padding: 0 1; }
    .assistant { margin: 1 0 0 0; padding: 0 1; }
    .tool-call { color: $accent; margin: 0 0 0 2; }
    .tool-result { color: $text-muted; margin: 0 0 0 4; }
    .notice { color: $warning; margin: 1 0 0 1; }
    """
    BINDINGS = [
        Binding("escape", "cancel", "Stop"),
        Binding("ctrl+n", "new_session", "New session"),
        Binding("ctrl+l", "clear", "Clear"),
        Binding("f2", "toggle_sidebar", "Sidebar"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self, graph, build=None, registry=None, model_name=None,
                 compact_tokens=None, trace=True):
        super().__init__()
        self.graph = graph
        self.build = build              # build(model_name) -> graph, for /model
        self.registry = registry
        self.model_name = model_name
        self.threshold = compact_tokens or int(
            os.getenv("MINIPI_COMPACT_TOKENS", DEFAULT_COMPACT_TOKENS))
        self.trace = trace and tracing.enabled()
        self.thread = str(uuid.uuid4())[:8]
        self.auto_allow: set[str] = set()
        self.busy = False
        self._busy_label = ""
        self._frame = 0
        self.cancel_event = threading.Event()
        self.turn_finished = threading.Event()  # set when a turn's worker thread is done
        self.turn_finished.set()
        self.ctx_tokens = 0
        self.turn_count = 0

    # ---------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        names = [f"/{n}" for n in COMMANDS]
        if self.registry:
            names += [f"/{n}" for n in self.registry.commands]
        yield Header()
        with Horizontal(id="body"):
            with Vertical(id="main"):
                yield VerticalScroll(id="chat")
                yield Static("", id="status")
                yield Input(placeholder="Message minipi, or / for commands",
                            id="prompt", suggester=SuggestFromList(names, case_sensitive=False))
            with VerticalScroll(id="sidebar"):
                yield Static("Session", classes="side-title")
                yield Static("", id="info")
                yield Static("Context (compacts at limit)", classes="side-title")
                yield ProgressBar(total=self.threshold, show_eta=False, id="ctx")
                yield Static("Usage", classes="side-title")
                yield Static("", id="usage")
                yield Static("Tool activity", classes="side-title")
                yield RichLog(id="activity", wrap=True, markup=True)
        yield Footer()

    async def on_mount(self) -> None:
        self.set_interval(0.1, self._tick)
        self.query_one("#prompt", Input).focus()
        self.refresh_sidebar()
        await self.add_notice("Enter sends. Esc stops a running turn. /help lists commands.")

    # ------------------------------------------------------- display helpers
    def _model(self) -> str:
        return self.model_name or os.getenv("MINIPI_MODEL", "gemini-2.5-flash")

    def refresh_sidebar(self, usage: dict | None = None) -> None:
        allowed = ", ".join(sorted(self.auto_allow)) or "none"
        self.sub_title = f"{self._model()} · session {self.thread}"
        self.query_one("#info", Static).update(
            f"model    {self._model()}\nsession  {self.thread}\n"
            f"folder   {Path.cwd().name}\nalways   {allowed}")
        self.query_one("#ctx", ProgressBar).update(
            total=self.threshold, progress=min(self.ctx_tokens, self.threshold))
        if usage:
            self.query_one("#usage", Static).update(
                f"model calls  {usage['llm_calls']}\ntool calls   {usage['tool_calls']}\n"
                f"tokens       {usage['total_tokens']}\nerrors       {usage['errors']}")

    async def _add(self, widget, *classes: str):
        for c in classes:
            widget.add_class(c)
        chat = self.query_one("#chat", VerticalScroll)
        await chat.mount(widget)
        chat.scroll_end(animate=False)
        return widget

    async def add_user(self, text: str):
        return await self._add(Static(Text(text)), "user")

    async def new_assistant(self):
        return await self._add(Markdown(""), "assistant")

    async def set_assistant_text(self, widget, text: str):
        await widget.update(text)
        self.query_one("#chat", VerticalScroll).scroll_end(animate=False)

    async def add_tool_call(self, name: str, args: dict):
        summary = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in args.items())
        await self._add(Static(Text(f"▸ {name}({summary})")), "tool-call")
        self.query_one("#activity", RichLog).write(
            f"[dim]{datetime.now():%H:%M:%S}[/] [cyan]{name}[/]")

    async def add_tool_result(self, name: str, content: str):
        short = " ".join(content.split())[:160]
        await self._add(Static(Text(short)), "tool-result")

    async def add_notice(self, text: str):
        await self._add(Static(Text(text)), "notice")

    def set_busy(self, label: str) -> None:
        self.busy = bool(label)
        self._busy_label = label
        if not label:
            self.query_one("#status", Static).update("")

    def _tick(self) -> None:
        if self.busy:
            self._frame = (self._frame + 1) % len(SPINNER)
            self.query_one("#status", Static).update(
                f"{SPINNER[self._frame]} {self._busy_label}…  (Esc to stop)")

    def show_approval(self, req: dict, callback) -> None:
        self.push_screen(ApprovalScreen(req), callback)

    # ----------------------------------------------------------------- input
    @on(Input.Submitted, "#prompt")
    async def _submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if self.busy:
            await self.add_notice("Still working. Press Esc to stop the current turn.")
            return
        if text.startswith("/"):
            await self.handle_command(text)
            return
        await self.add_user(text)
        self.start_turn(text)

    async def handle_command(self, text: str) -> None:
        name, _, arg = text[1:].partition(" ")
        arg = arg.strip()
        if name in ("exit", "quit"):
            self.exit()
        elif name == "help":
            lines = [f"/{n}  {h}" for n, h in COMMANDS.items()]
            if self.registry:
                lines += [f"/{n}  {c.help} (extension)" for n, c in self.registry.commands.items()]
            await self.add_notice("\n".join(lines))
        elif name == "clear":
            await self.query_one("#chat", VerticalScroll).remove_children()
        elif name == "new":
            await self.action_new_session()
        elif name == "resume":
            await self.resume_session(arg)
        elif name == "model":
            await self.switch_model(arg)
        elif name == "compact":
            self.compact_worker()
        elif name == "trace":
            await self.show_trace()
        elif name == "extensions":
            await self.show_extensions()
        elif self.registry and name in self.registry.commands:
            try:
                result = self.registry.commands[name].fn(arg)
            except Exception as e:
                result = f"command failed: {e}"
            if result:
                await self.add_notice(str(result))
        else:
            await self.add_notice(f"unknown command: /{name}  (try /help)")

    async def switch_model(self, name: str) -> None:
        if not name:
            await self.add_notice(f"model: {self._model()}")
            return
        if self.build is None:
            await self.add_notice("model switching is not available here")
            return
        try:
            self.graph = self.build(name)
            self.model_name = name
            self.refresh_sidebar()
            await self.add_notice(f"switched to {name}")
        except Exception as e:
            await self.add_notice(f"could not switch: {e}")

    async def show_trace(self) -> None:
        events = tracing.load_events(tracing.trace_path(self.thread))
        if not events:
            await self.add_notice("no trace yet" if self.trace else "tracing is off")
            return
        s = tracing.summarize(events)
        lines = [f"model calls {s['llm_calls']} ({s['llm_ms'] / 1000:.1f}s)   tokens "
                 f"{s['input_tokens']} in / {s['output_tokens']} out",
                 f"tool calls  {s['tool_calls']} ({s['tool_ms'] / 1000:.1f}s)   errors {s['errors']}"]
        lines += [f"  {n}: {r['calls']} calls, {r['ms']:.0f} ms"
                  for n, r in sorted(s["by_tool"].items())]
        await self.add_notice("\n".join(lines))

    async def show_extensions(self) -> None:
        reg = self.registry
        if not reg or not (reg.loaded or reg.errors):
            await self.add_notice("no extensions loaded")
            return
        lines = [f"ok  {p}" for p in reg.loaded] + [f"FAILED {p}: {e}" for p, e in reg.errors.items()]
        lines += [f"tool {t.name}" + (" (needs approval)" if t.name in reg.dangerous else "")
                  for t in reg.tools]
        await self.add_notice("\n".join(lines))

    async def resume_session(self, thread: str) -> None:
        if not thread:
            await self.add_notice("usage: /resume <session id>")
            return
        self.thread = thread
        self.auto_allow.clear()
        await self.query_one("#chat", VerticalScroll).remove_children()
        values = self.graph.get_state({"configurable": {"thread_id": thread}}).values
        msgs = values.get("messages", [])
        for m in msgs:
            text = m.text if m.type in ("human", "ai") else ""
            if not text:
                continue
            if m.type == "human":
                await self.add_user(text)
            else:
                widget = await self.new_assistant()
                await widget.update(text)
        self.ctx_tokens = estimate_tokens(msgs)
        self.refresh_sidebar()
        await self.add_notice(f"resumed {thread} ({len(msgs)} messages)" if msgs
                              else f"session {thread} has no history yet")

    # --------------------------------------------------------------- actions
    async def action_new_session(self) -> None:
        if self.busy:
            return
        self.thread = str(uuid.uuid4())[:8]
        self.auto_allow.clear()
        self.ctx_tokens = 0
        await self.query_one("#chat", VerticalScroll).remove_children()
        self.refresh_sidebar()
        await self.add_notice(f"new session {self.thread}")

    async def action_clear(self) -> None:
        await self.query_one("#chat", VerticalScroll).remove_children()

    def action_toggle_sidebar(self) -> None:
        self.query_one("#sidebar").toggle_class("hidden")

    def action_cancel(self) -> None:
        if self.busy:
            self.cancel_event.set()

    # --------------------------------------------------------------- workers
    def _config(self) -> dict:
        config = {"configurable": {"thread_id": self.thread}}
        if self.trace:
            config["callbacks"] = [tracing.TraceHandler(tracing.trace_path(self.thread))]
        return config

    def on_unmount(self) -> None:
        # Quitting mid-turn (even at an approval dialog) must release the worker thread,
        # otherwise the process would hang waiting for an answer nobody can give.
        self.cancel_event.set()

    def start_turn(self, text: str) -> None:
        self.cancel_event.clear()
        self.turn_finished.clear()
        self.set_busy("thinking")
        self.query_one("#prompt", Input).placeholder = "working… (Esc to stop)"
        self.turn_worker(text)

    @work(thread=True, exclusive=True)
    def turn_worker(self, text: str) -> None:
        config = self._config()
        ui = TextualTurnUI(self)
        try:
            if repair_dangling(self.graph, config):
                self.call_from_thread(self.add_notice, "closed an unfinished tool call")
            drive_turn(self.graph, {"messages": [("user", text)]}, config, ui, self.auto_allow)
        except TurnCancelled:
            repair_dangling(self.graph, config)
            if self.is_running:
                self.call_from_thread(self.add_notice, "stopped")
        except Exception as e:  # API errors etc. must not kill the app
            if self.is_running:
                self.call_from_thread(self.add_notice, f"error: {type(e).__name__}: {e}")
        finally:
            try:
                msgs = self.graph.get_state(config).values.get("messages", [])
                events = tracing.load_events(tracing.trace_path(self.thread)) if self.trace else []
                usage = tracing.summarize(events) if events else None
                self.call_from_thread(self._turn_done, estimate_tokens(msgs), usage)
            except RuntimeError:
                pass  # app already closed
            finally:
                self.turn_finished.set()

    def _turn_done(self, ctx_tokens: int, usage: dict | None) -> None:
        self.ctx_tokens = ctx_tokens
        self.turn_count += 1
        self.set_busy("")
        prompt = self.query_one("#prompt", Input)
        prompt.placeholder = "Message minipi, or / for commands"
        prompt.focus()
        self.refresh_sidebar(usage)

    @work(thread=True, exclusive=True)
    def compact_worker(self) -> None:
        from .agent import make_model
        config = {"configurable": {"thread_id": self.thread}}
        self.call_from_thread(self.set_busy, "compacting")
        try:
            values = self.graph.get_state(config).values
            msgs = values.get("messages", [])
            upd = compact_state(make_model(self.model_name), msgs, values.get("summary", ""),
                                threshold=0, force=True)
            if upd is None:
                note = "nothing to compact yet"
            else:
                self.graph.update_state(config, upd, as_node="compact")
                after = self.graph.get_state(config).values["messages"]
                note = f"compacted: ~{estimate_tokens(msgs)} -> ~{estimate_tokens(after)} tokens"
                self.ctx_tokens = estimate_tokens(after)
        except Exception as e:
            note = f"compact failed: {e}"
        self.call_from_thread(self.set_busy, "")
        self.call_from_thread(self.refresh_sidebar)
        self.call_from_thread(self.add_notice, note)


def main():
    from dotenv import load_dotenv
    from langgraph.checkpoint.sqlite import SqliteSaver
    from rich.console import Console

    from .agent import build_graph
    from .plugins import GLOBAL_DIR, load_extensions, project_dir
    from .tools import TOOLS

    load_dotenv()
    db = Path.home() / ".minipi" / "sessions.db"
    db.parent.mkdir(exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(db, check_same_thread=False))

    console = Console()
    dirs = [GLOBAL_DIR]
    proj = project_dir()
    if proj.is_dir() and any(proj.glob("*.py")):
        # extensions are arbitrary code, so project-local ones need consent
        ans = console.input(f"[yellow]Load project extensions from {proj}? (y/n) [/]")
        if ans.strip().lower().startswith("y"):
            dirs.append(proj)
    registry = load_extensions(dirs, reserved_tools={t.name for t in TOOLS})

    def build(name=None):
        return build_graph(saver, model_name=name, registry=registry)

    MinipiApp(build(), build=build, registry=registry).run()


if __name__ == "__main__":
    main()
