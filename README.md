# minipi
Minimal terminal coding agent: LangGraph + LangChain + Gemini.
Inspired by earendil-works/pi (design inspiration only).

## Setup
    python -m venv .venv && .venv\Scripts\activate
    pip install -e .
    copy .env.example .env   # add your key
    minipi

## Features
- LangGraph loop (agent -> tools -> agent) with token streaming
- Tools: read_file, write_file, edit_file (diff shown at approval), list_files, bash (paths sandboxed to the workspace)
- Human-in-the-loop approval for write_file / bash via `interrupt()`
- Persistent sessions in SQLite (/new, /resume <id>)
- Context compaction: when history exceeds `MINIPI_COMPACT_TOKENS` (default 30000),
  older turns are summarized into a running summary; `/compact` forces it
- Eval harness: `minipi-eval` runs 8 tasks and reports pass/fail, tool calls, tokens
- Tests: `pip install -e ".[dev]" && pytest` (no API key needed)
- Extensions: drop a `.py` with `register(api)` into `~/.minipi/extensions/` (or
  `./.minipi/extensions/`, loaded only after you confirm). Extensions can add tools
  (optionally approval-gated), slash commands, system-prompt text, and `tool_call`
  hooks that veto calls. A broken extension is skipped, never fatal.
  See `examples/extensions/git_tools.py`; `/extensions` lists what is loaded.

