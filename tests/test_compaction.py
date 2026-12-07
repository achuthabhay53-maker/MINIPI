from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from minipi.agent import build_graph
from minipi.compaction import compact_state, estimate_tokens, find_cut


class FakeLLM:
    """Scripted chat model; every invoke() pops the next reply."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.prompts.append(messages)
        return self.script.pop(0)


def convo(turns=4):
    msgs, i = [], 0
    for t in range(turns):
        msgs.append(HumanMessage(f"task {t} " + "x" * 400, id=f"h{t}"))
        msgs.append(AIMessage("", id=f"a{t}", tool_calls=[
            {"name": "read_file", "args": {"path": "f"}, "id": f"c{t}"}]))
        msgs.append(ToolMessage("out " * 50, tool_call_id=f"c{t}", id=f"t{t}"))
        msgs.append(AIMessage(f"done {t}", id=f"d{t}"))
    return msgs


def test_estimate_tokens_grows_with_content():
    assert estimate_tokens(convo(4)) > estimate_tokens(convo(1)) > 0


def test_find_cut_lands_on_user_message_and_keeps_enough():
    msgs = convo(4)  # 16 messages
    cut = find_cut(msgs, keep=6)
    assert msgs[cut].type == "human"
    assert len(msgs) - cut >= 6


def test_find_cut_none_for_single_turn():
    assert find_cut(convo(1), keep=2) is None


def test_below_threshold_is_noop():
    assert compact_state(FakeLLM([]), convo(4), "", threshold=10**9) is None


def test_compaction_removes_old_and_sets_summary():
    msgs = convo(4)
    upd = compact_state(FakeLLM([AIMessage("SUMMARY")]), msgs, "", threshold=1, keep=6)
    removed = {m.id for m in upd["messages"]}
    assert upd["summary"] == "SUMMARY"
    assert "h0" in removed and "d3" not in removed
    # no tool result is left orphaned from its tool call
    kept = [m for m in msgs if m.id not in removed]
    assert kept[0].type == "human"


def test_existing_summary_is_passed_to_summarizer():
    fake = FakeLLM([AIMessage("S2")])
    compact_state(fake, convo(4), "OLD-SUMMARY", threshold=1, keep=6)
    assert "OLD-SUMMARY" in fake.prompts[0][0].content


def test_graph_compacts_and_injects_summary():
    # Script order: summarizer call first (compact node), then the agent reply.
    llm = FakeLLM([AIMessage("SUMMARY TEXT"), AIMessage("ok")])
    graph = build_graph(MemorySaver(), model=llm, compact_tokens=1)
    cfg = {"configurable": {"thread_id": "t"}}
    graph.update_state(cfg, {"messages": convo(4)}, as_node="tools")
    graph.invoke({"messages": [("user", "new question")]}, cfg)
    values = graph.get_state(cfg).values
    assert values["summary"] == "SUMMARY TEXT"
    assert len(values["messages"]) < 18
    agent_prompt = llm.prompts[-1]
    assert "SUMMARY TEXT" in agent_prompt[0].content
