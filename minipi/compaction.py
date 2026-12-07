"""Context compaction: summarize old turns when the history gets too long.

Old messages are removed from graph state and folded into a running `summary`
string, which the agent node injects into the system prompt. Cuts only happen
at user-message boundaries so tool calls are never separated from their results.
"""
from langchain_core.messages import AnyMessage, HumanMessage, RemoveMessage

SUMMARY_PROMPT = (
    "You maintain the memory of a coding agent. Merge the existing summary and "
    "the new conversation excerpt into ONE concise summary (under 300 words). "
    "Keep: the user's goals, decisions made, files created/changed (with paths), "
    "commands run and their outcomes, errors hit, and unfinished work. "
    "Drop pleasantries and raw tool output.\n\n"
    "EXISTING SUMMARY:\n{summary}\n\nNEW EXCERPT:\n{transcript}\n\nUpdated summary:"
)


def estimate_tokens(messages: list[AnyMessage]) -> int:
    """Rough token estimate (~4 chars/token); good enough for a threshold."""
    chars = 0
    for m in messages:
        chars += len(str(m.content))
        for c in getattr(m, "tool_calls", None) or []:
            chars += len(str(c.get("args", "")))
    return chars // 4


def find_cut(messages: list[AnyMessage], keep: int) -> int | None:
    """Index of the first message to KEEP: the latest user message that still
    leaves at least `keep` messages. None if there is no safe boundary."""
    n = len(messages)
    cuts = [i for i, m in enumerate(messages) if i > 0 and m.type == "human"
            and n - i >= keep]
    return cuts[-1] if cuts else None


def render(messages: list[AnyMessage], limit: int = 600) -> str:
    lines = []
    for m in messages:
        text = str(m.content)
        text = text if len(text) <= limit else text[:limit] + " ...[truncated]"
        calls = "".join(f" [call {c['name']}({c['args']})]"
                        for c in getattr(m, "tool_calls", None) or [])
        lines.append(f"{m.type.upper()}: {text}{calls}")
    return "\n".join(lines)


def _text(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in c)


def compact_state(summarizer, messages: list[AnyMessage], summary: str,
                  threshold: int, keep: int = 6, force: bool = False) -> dict | None:
    """Return a state update ({messages: removals, summary}) or None if no-op."""
    if not force and estimate_tokens(messages) < threshold:
        return None
    cut = find_cut(messages, keep)
    if cut is None:
        return None
    old = messages[:cut]
    prompt = SUMMARY_PROMPT.format(summary=summary or "(none)", transcript=render(old))
    new_summary = _text(summarizer.invoke([HumanMessage(prompt)])).strip()
    return {"messages": [RemoveMessage(id=m.id) for m in old], "summary": new_summary}
