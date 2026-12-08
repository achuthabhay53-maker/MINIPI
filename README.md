# minipi

A small terminal coding agent built with **LangGraph**, **LangChain** and **Gemini**.
It reads and edits files and runs commands in your project, and asks before anything
that changes your machine.

I built it to understand how agent harnesses work end to end: the tool-calling loop,
human-in-the-loop safety, memory limits, extensibility, and how to measure whether an
agent actually works. The design is inspired by [pi](https://github.com/earendil-works/pi)
(a minimal, extensible coding-agent harness). This is an independent, much smaller
implementation in Python, and no code was copied.

## What it looks like

```
> change add in calc.py to take a third argument c
-> list_files {}
-> read_file {'path': 'calc.py'}
-> edit_file {'path': 'calc.py', 'old_string': 'def add(a, b):', 'new_string': 'def add(a, b, c):'}
╭──────────────────────── Approve? ────────────────────────╮
│ edit_file calc.py                                        │
│ --- before                                               │
│ +++ after                                                │
│ @@ -1 +1 @@                                              │
│ -def add(a, b):                                          │
│ +def add(a, b, c):                                       │
╰──────────────────────────────────────────────────────────╯
Allow? (y/n) y
Edited calc.py
```

## Quick start

Requires Python 3.10+ and a Gemini API key.

```powershell
git clone <this repo> && cd minipi
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env            # then add GOOGLE_API_KEY
```

Run it from the folder you want the agent to work in (the agent can only touch
files under the directory where you start it). The simplest way is its own window:

```powershell
cd path\to\your\project
path\to\minipi\.venv\Scripts\minipi-window.exe   # opens minipi in a separate terminal window
```

That window uses the **plain** look: an ordinary `minipi>` prompt with up-arrow history and
Tab completion, answers as plain text, and approvals as a `y / n / a` question. There are
no colors, boxes, spinner or status bar. If minipi crashes, the window stays open so you can
read the error.

Other ways to run the same agent, in any terminal:

```powershell
minipi --plain     # the plain look, in the current terminal
minipi             # colored CLI: live Markdown, spinner, status bar
minipi-tui         # full-screen app: chat, sidebar, approval dialogs
minipi-window --fancy   # separate window with the colored CLI
```

On macOS `minipi-window` opens Terminal.app; on Linux it uses the first of
`x-terminal-emulator`, `gnome-terminal`, `konsole` or `xterm` (both untested).
Set `MINIPI_PLAIN=1` to make plain the default everywhere.

**Full-screen app keys:** Enter sends, **Esc** stops a running turn, `Ctrl+N` new session,
`Ctrl+L` clear screen, `F2` toggles the sidebar, `Ctrl+Q` quits. Approvals open a dialog
(`y` allow, `a` always for this tool this session, `n` deny) showing a highlighted diff for
edits, the command for `bash`, or the file content for writes. The sidebar shows the session,
a context meter that fills toward the compaction limit, token/tool-call usage, and a tool log.

| Setting (`.env`) | Meaning |
|---|---|
| `GOOGLE_API_KEY` | Your Gemini key |
| `MINIPI_VERTEX=1` | Use this if the key is a Vertex AI express-mode key |
| `MINIPI_MODEL` | Model name, default `gemini-2.5-flash` |
| `MINIPI_COMPACT_TOKENS` | History size that triggers compaction, default `30000` |

Commands in both front ends: `/help`, `/new`, `/resume <id>`, `/model <name>`,
`/compact`, `/trace`, `/extensions`, `/exit` (plus `/clear` in the full-screen app).

## How it works

```mermaid
flowchart LR
    U([You]) --> CLI[CLI: streaming + approval prompts]
    CLI --> G
    subgraph G[LangGraph agent]
        direction LR
        C[compact] --> A[agent: Gemini + tools bound]
        A -->|tool calls| T[tools]
        T --> C
        A -->|final answer| E([end])
    end
    T -. dangerous tool? .-> H{{interrupt: ask the user}}
    H -. approve / deny .-> T
    G <--> S[(SQLite checkpoints)]
    X[Extensions] -. tools, hooks, commands, prompts .-> G
```

- **Agent loop.** A LangGraph `StateGraph`: `compact -> agent -> tools -> compact -> ...`
  until the model answers without calling a tool.
- **Tools.** `read_file`, `write_file`, `edit_file`, `list_files`, `bash`. The file tools
  refuse paths outside the working directory. `edit_file` does an exact, unique-match
  replacement and rejects missing, ambiguous or empty matches.
- **Two front ends, one loop.** The streaming + approval logic lives once in `turn.py`
  (`drive_turn`), behind a small `TurnUI` interface. The Rich CLI and the Textual app each
  implement it, so safety behaviour (approvals, "always", cancellation) cannot drift
  between them. The Textual app runs the agent in a worker thread and marshals every
  screen update back to the UI thread; quitting while an approval dialog is open releases
  the worker instead of hanging.
- **Human in the loop.** `write_file`, `edit_file` and `bash` pause the graph with
  LangGraph's `interrupt()`. The approval pass runs before any tool executes, so a
  resumed graph never repeats a side effect. Edits are shown as a diff.
- **Sessions.** State is checkpointed to SQLite (`~/.minipi/sessions.db`), so
  `/resume <id>` continues a conversation after restarting.
- **Context compaction.** Past `MINIPI_COMPACT_TOKENS`, older turns are summarized into a
  running summary that is injected into the system prompt. Cuts happen only at user-message
  boundaries, so a tool call is never separated from its result (which providers reject).
- **Streaming.** Tokens are rendered live as Markdown while they arrive (with a spinner while
  the model thinks), with a fallback for non-streaming models.
- **Terminal UI** (`prompt_toolkit` + `rich`): arrow-key history that persists across runs,
  Tab-completion of `/commands` (including extension commands), multi-line input
  (Alt+Enter or Ctrl+J for a new line, Enter sends), and a status bar showing model, session,
  approximate context size, and always-allowed tools.
- **Approvals.** `(y)es / (n)o / (a)lways for this tool this session`. Extension hooks can
  still veto a call even after "always".
- **Ctrl+C safety.** Interrupting mid-turn closes any unfinished tool call so the history
  stays valid and the session can continue.

### Extensions

An extension is a Python file with a `register(api)` function, placed in
`~/.minipi/extensions/` (or `./.minipi/extensions/`, loaded only after you confirm,
because extensions run arbitrary code).

```python
from langchain_core.tools import tool

@tool
def git_commit(message: str) -> str:
    """Stage everything and commit."""
    ...

def register(api):
    api.add_tool(git_commit, dangerous=True)          # needs user approval
    api.on_tool_call(lambda name, args:               # veto before the user is asked
        "blocked" if name == "bash" and "rm -rf" in args.get("command", "") else None)
    api.add_command("gs", lambda arg: "...", "show git status")
    api.add_system_prompt("Only commit when the user explicitly asks.")
```

A broken extension is skipped and rolled back rather than crashing the agent, extensions
cannot replace built-in tools, and a hook that crashes blocks the call (fail closed).
A full example is in [examples/extensions/git_tools.py](examples/extensions/git_tools.py).

## Tracing and observability

Every model call and tool call is recorded to `~/.minipi/traces/<session>.jsonl` with
duration, token counts, and truncated input/output. It needs no account and no network.
`/trace` summarizes the current session:

```
trace C:\Users\you\.minipi\traces\5d4b6b6e.jsonl
  model calls: 2  (1.6s)   tokens: 603 in / 61 out (664 total)
  tool calls:  1  (0.0s)   errors: 0
    read_file: 1 calls, 2 ms
```

Traces include file contents and command output (truncated to 500 characters per field)
and stay on your machine. Turn them off with `MINIPI_TRACE=0`.

For hosted traces with a UI, LangGraph supports LangSmith through environment variables
alone, with no code changes (not tested in this repo):

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=minipi
```

## Testing and evals

**Unit tests** need no API key; they drive the real graph with scripted fake models:

```powershell
pytest
```

They cover the tools (including path escapes), the approval flow (nothing runs before
approval, denials are respected), compaction, the extension loader, streaming output and
the eval harness itself.

**Evals** run the real model on 8 small coding tasks in throwaway workspaces, auto-approving
tools, and check the result with code (not another LLM):

```powershell
minipi-eval                      # all tasks
minipi-eval --task fix_bug       # one task
```

It reports pass/fail, tool calls, tokens and time per task. Latest full run: **8/8 passed,
about 17.6k tokens total** (Gemini 2.5 Flash; results vary between runs since the model is
non-deterministic, and these are small tasks, not a benchmark).

### What the evals found

The first run was 7/8. `count_py_files` failed about 80% of the time, and tracing the tool
calls showed two separate causes:

1. The model wrote Unix shell pipelines (`ls | wc -l`), but on Windows `bash` runs through
   `cmd.exe`, where they silently do nothing. **Fix:** the system prompt now states the OS
   and shell and prefers the built-in tools over shell commands.
2. It then called `list_files('*.py')` without knowing `*` is not recursive, and missed
   files in subfolders. **Fix:** the tool description now explains `**/*.py`.

After both fixes the task passed 5/5 runs. Fixing only the first made the failure
consistent instead of occasional, which is why the cause was worth tracing rather than
re-running.

## Design decisions

- **Approval gates over sandboxes.** The simplest effective safety control for a local agent
  is to ask before side effects. pi deliberately has no permission system; I added one.
- **Hooks run before approval.** A policy hook can reject a call without bothering the user.
- **Programmatic eval checks.** Checks run the produced code or compare file contents,
  so results do not depend on a judge model.
- **Fake models in tests.** The graph accepts an injected model, so the full loop,
  including interrupts, is tested offline in about 2 seconds.

## Limitations

- **`bash` is not sandboxed.** The path restriction applies to the file tools only; an
  approved shell command can touch anything your user can. Approval is the control. A
  container or VM sandbox would be the next step.
- Compaction cannot cut inside a single very long turn (no safe boundary), only between turns.
- Gemini only; the model layer is LangChain's, so adding providers is a small change but
  is untested here.
- Not yet implemented: MCP client support, sub-agents.

## Project layout

```
minipi/
  agent.py        LangGraph graph, system prompt, approval gate
  tools.py        built-in tools and the dangerous-tool set
  compaction.py   history summarization
  tracing.py      local JSONL tracing (callback handler)
  plugins.py      extension loader and API
  turn.py         shared streaming + approval loop (UI-agnostic `drive_turn`)
  cli.py          line-based front end (plain or colored): chat loop, slash commands
  launch.py       minipi-window: opens minipi in its own terminal window
  ui.py           line editor (history, completion) and live streaming view
  tui.py          full-screen Textual front end (worker thread + modal approvals)
  evals/          eval tasks and runner
tests/            pytest suite (no API key needed)
examples/extensions/
```
