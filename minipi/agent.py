"""LangGraph agent: agent -> (approval gate) -> tools -> agent."""
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import interrupt

from .tools import TOOLS, DANGEROUS

SYSTEM = SystemMessage(
    "You are minipi, a concise coding agent working in the user's current "
    "directory. Use tools to inspect and change files. Prefer small, "
    "correct edits and explain what you did briefly."
)
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def make_model(name: str | None = None):
    name = name or os.getenv("MINIPI_MODEL", "gemini-2.5-flash")
    kwargs = {"vertexai": True} if os.getenv("MINIPI_VERTEX") == "1" else {}
    return init_chat_model(name, model_provider="google_genai", **kwargs)


def build_graph(checkpointer, model_name: str | None = None, model=None):
    """`model` lets tests inject a fake chat model (must support bind_tools)."""
    llm = (model or make_model(model_name)).bind_tools(TOOLS)

    def call_model(state: MessagesState):
        return {"messages": [llm.invoke([SYSTEM, *state["messages"]])]}

    def run_tools(state: MessagesState):
        calls = state["messages"][-1].tool_calls
        # 1) approval pass first, so no side effects run before an interrupt re-executes
        decisions = {}
        for c in calls:
            if c["name"] in DANGEROUS:
                decisions[c["id"]] = interrupt({"tool": c["name"], "args": c["args"]})
        # 2) execute
        out = []
        for c in calls:
            if decisions.get(c["id"], True) is False:
                result = "User denied this action."
            else:
                try:
                    result = TOOLS_BY_NAME[c["name"]].invoke(c["args"])
                except Exception as e:  # surface errors to the model
                    result = f"Error: {e}"
            out.append(ToolMessage(str(result), tool_call_id=c["id"], name=c["name"]))
        return {"messages": out}

    def route(state: MessagesState):
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)
