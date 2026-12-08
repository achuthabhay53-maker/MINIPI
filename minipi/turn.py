"""UI-agnostic driver for one agent turn.

Both front ends (the Rich line CLI and the Textual full-screen app) implement the
small `TurnUI` interface below; this module owns the streaming + approval loop so
the logic exists once.
"""
import difflib
from typing import Protocol

from langchain_core.messages import ToolMessage
from langgraph.types import Command


class TurnCancelled(Exception):
    """Raised when the UI asks to stop the turn (e.g. the user pressed Esc)."""


class TurnUI(Protocol):
    def thinking(self) -> None: ...                 # waiting on the model
    def token(self, text: str) -> None: ...         # a streamed piece of the answer
    def end_message(self) -> None: ...              # the streamed answer is complete
    def message(self, text: str) -> None: ...       # full answer (non-streaming models)
    def tool_call(self, name: str, args: dict) -> None: ...
    def tool_result(self, name: str, content: str) -> None: ...
    def notice(self, text: str) -> None: ...        # informational line
    def approve(self, req: dict) -> str: ...        # returns "yes" | "no" | "always"
    def cancelled(self) -> bool: ...
    def finish(self) -> None: ...                   # always called when the turn ends


def resolve_approval(ui: TurnUI, req: dict, auto_allow: set[str]) -> bool:
    """Decide an approval request, honouring 'always allow this tool this session'."""
    if req["tool"] in auto_allow:
        ui.notice(f"auto-approved: {req['tool']} (allowed for this session)")
        return True
    choice = ui.approve(req)
    if choice == "always":
        auto_allow.add(req["tool"])
        return True
    return choice == "yes"


def drive_turn(graph, inp, config, ui: TurnUI, auto_allow: set[str] | None = None) -> None:
    """Run the graph for one user turn, streaming events to `ui` and handling
    approval interrupts until the graph finishes. Raises TurnCancelled if the UI
    cancels (state is left as-is; call cli.repair_dangling afterwards)."""
    auto_allow = auto_allow if auto_allow is not None else set()
    try:
        while True:
            interrupted = None
            streamed = False  # agent text already shown token by token
            ui.thinking()
            for mode, data in graph.stream(inp, config, stream_mode=["messages", "updates"]):
                if ui.cancelled():
                    raise TurnCancelled()
                if mode == "messages":
                    chunk, meta = data
                    if meta.get("langgraph_node") == "agent" and chunk.text:
                        ui.token(chunk.text)
                        streamed = True
                    continue
                for node, update in data.items():
                    if node == "__interrupt__":
                        interrupted = update[0].value
                        continue
                    if not update:  # e.g. the compact node had nothing to do
                        continue
                    for m in update.get("messages", []):
                        ui.end_message()
                        if node == "agent":
                            for c in m.tool_calls:
                                ui.tool_call(c["name"], c["args"])
                            if m.text and not streamed:  # non-streaming fallback
                                ui.message(m.text)
                            streamed = False
                        else:
                            ui.tool_result(getattr(m, "name", "") or "tool", str(m.content))
                    if node == "tools":
                        ui.thinking()  # the model is about to be called again
            ui.end_message()
            if not interrupted:
                return
            inp = Command(resume=resolve_approval(ui, interrupted, auto_allow))
    finally:
        ui.finish()


def describe_call(name: str, args: dict) -> str:
    """One short line for a tool call, e.g. 'read_file calc.py' or 'bash: dir /b'."""
    if name in ("read_file", "write_file", "edit_file"):
        return f"{name} {args.get('path', '')}"
    if name == "list_files":
        return f"list_files {args.get('pattern', '**/*')}"
    if name == "bash":
        return f"bash: {args.get('command', '')}"
    compact = ", ".join(f"{k}={str(v)[:40]}" for k, v in args.items())
    return f"{name}({compact})"


def approval_text(req: dict, max_lines: int = 20) -> str:
    """Human-readable approval text: first line says what will happen, the rest shows
    it (a diff for edits, the real file content for writes, the command for bash)."""
    tool, args = req["tool"], req["args"]
    if tool == "edit_file":
        diff = difflib.unified_diff(
            args.get("old_string", "").splitlines(), args.get("new_string", "").splitlines(),
            "before", "after", lineterm="", n=2)
        return f"edit_file {args.get('path')}\n" + "\n".join(diff)
    if tool == "write_file":
        lines = str(args.get("content", "")).splitlines()
        shown = lines[:max_lines]
        if len(lines) > max_lines:
            shown.append(f"... ({len(lines) - max_lines} more lines)")
        return f"write_file {args.get('path')} ({len(lines)} lines)\n" + "\n".join(shown)
    if tool == "bash":
        return f"run command: {args.get('command', '')}"
    return f"{tool}\n{args}"


def repair_dangling(graph, config) -> bool:
    """If the last message is a tool call with no result (cancelled mid-turn, or a
    session abandoned at an approval prompt), answer it so the history stays valid.
    Providers reject a tool call that is never followed by its result."""
    msgs = graph.get_state(config).values.get("messages", [])
    if not msgs or msgs[-1].type != "ai" or not getattr(msgs[-1], "tool_calls", None):
        return False
    results = [ToolMessage("Interrupted by user; not executed.", tool_call_id=c["id"],
                           name=c["name"]) for c in msgs[-1].tool_calls]
    graph.update_state(config, {"messages": results}, as_node="tools")
    return True
