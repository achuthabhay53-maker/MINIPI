"""LangGraph agent: compact -> agent -> (approval gate) -> tools -> compact -> ..."""
import os
import platform
import sys
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import interrupt

from .compaction import compact_state
from .plugins import Registry
from .tools import TOOLS, DANGEROUS


def _environment_note() -> str:
    if sys.platform == "win32":
        shell = "cmd.exe (not bash: no ls/wc/grep/sed or other Unix tools)"
    else:
        shell = "/bin/sh"
    return f"Platform: {platform.system()}. The bash tool runs commands through {shell}."


SYSTEM = SystemMessage(
    "You are minipi, a concise coding agent working in the user's current "
    "directory. Use tools to inspect and change files. Prefer small, "
    "correct edits and explain what you did briefly. "
    "Prefer the built-in tools (list_files, read_file, edit_file) over shell "
    "commands for inspecting and changing files, since shell syntax is "
    "platform-specific. Never guess facts you can check with a tool. "
    "Be proactive: when asked to explain, review or understand code, explore it "
    "yourself (list files, then read the main ones) and give a concrete answer "
    "that names specific files and functions. Do not ask the user which file to "
    "look at unless the request is genuinely ambiguous. "
    "Your tools only read and write text files, but that does not limit the code "
    "you can write: you can write programs for any task, including ones that need "
    "third-party packages (for example pypdf for PDFs); name the package to install. "
    "When asked to write a program or function, save complete, working code to a "
    "file with write_file (never placeholders, commented-out code or `pass` stubs), "
    "then say in one or two sentences what it does and how to run it. "
    "A request to explain the files (even 'in short') always means: list them, read "
    "every source file with read_file, then say in one or two sentences what each one "
    "does. A list of file names alone is never an acceptable answer. Never describe a "
    "file you have not read; do not guess from file names. "
    "When you need tools, call them first and write nothing else in that message; "
    "write your answer only after you have the tool results. "
    + _environment_note()
)

PLAIN_STYLE = (
    "The user's terminal shows raw text, not Markdown. Write plain text: no **bold**, "
    "no backticks, no # headings, no tables. Use '- ' for lists."
)
DEFAULT_COMPACT_TOKENS = 30_000


class AgentState(MessagesState):
    summary: str  # running summary of compacted history (see compaction.py)


def make_model(name: str | None = None):
    name = name or os.getenv("MINIPI_MODEL", "gemini-2.5-flash")
    kwargs = {"vertexai": True} if os.getenv("MINIPI_VERTEX") == "1" else {}
    return init_chat_model(name, model_provider="google_genai", **kwargs)


def build_graph(checkpointer, model_name: str | None = None, model=None,
                compact_tokens: int | None = None, registry: Registry | None = None,
                extra_prompt: str | None = None):
    """`model` lets tests inject a fake chat model (must support bind_tools).
    History is summarized once it exceeds `compact_tokens` (env MINIPI_COMPACT_TOKENS).
    `extra_prompt` adds front-end specific instructions (e.g. PLAIN_STYLE)."""
    registry = registry or Registry()
    all_tools = [*TOOLS, *registry.tools]
    tools_by_name = {t.name: t for t in all_tools}
    dangerous = DANGEROUS | registry.dangerous
    base = model or make_model(model_name)
    llm = base.bind_tools(all_tools)
    threshold = compact_tokens or int(
        os.getenv("MINIPI_COMPACT_TOKENS", DEFAULT_COMPACT_TOKENS))

    def compact(state: AgentState):
        return compact_state(base, state["messages"], state.get("summary", ""),
                             threshold) or {}

    def call_model(state: AgentState):
        # cwd is read per call: the user can ask "which folder?", and evals chdir
        text = (SYSTEM.content + f"\nWorking directory: {Path.cwd()} (you already know "
                "this; answer questions about it directly, without a tool call)")
        if extra_prompt:
            text += "\n\n" + extra_prompt
        if registry.prompts:
            text += "\n\n" + "\n".join(registry.prompts)
        if state.get("summary"):
            text += ("\n\nSummary of the earlier conversation "
                     "(older messages were compacted):\n" + state["summary"])
        system = SystemMessage(text)
        return {"messages": [llm.invoke([system, *state["messages"]])]}

    def run_tools(state: AgentState):
        calls = state["messages"][-1].tool_calls
        # 1) approval pass first, so no side effects run before an interrupt re-executes
        # (extension hooks may veto a call; vetoed calls never reach approval)
        blocked = {c["id"]: m for c in calls
                   if (m := registry.check_tool_call(c["name"], c["args"]))}
        decisions = {}
        for c in calls:
            if c["id"] not in blocked and c["name"] in dangerous:
                decisions[c["id"]] = interrupt({"tool": c["name"], "args": c["args"]})
        # 2) execute
        out = []
        for c in calls:
            if c["id"] in blocked:
                result = blocked[c["id"]]
            elif decisions.get(c["id"], True) is False:
                result = "User denied this action."
            else:
                try:
                    result = tools_by_name[c["name"]].invoke(c["args"])
                except Exception as e:  # surface errors to the model
                    result = f"Error: {e}"
            out.append(ToolMessage(str(result), tool_call_id=c["id"], name=c["name"]))
        return {"messages": out}

    def route(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(AgentState)
    g.add_node("compact", compact)
    g.add_node("agent", call_model)
    g.add_node("tools", run_tools)
    g.add_edge(START, "compact")
    g.add_edge("compact", "agent")
    g.add_conditional_edges("agent", route, ["tools", END])
    g.add_edge("tools", "compact")
    return g.compile(checkpointer=checkpointer)
