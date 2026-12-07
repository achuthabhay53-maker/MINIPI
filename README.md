# minipi
Minimal terminal coding agent: LangGraph + LangChain + Gemini.
Inspired by earendil-works/pi (design inspiration only).

## Setup
    python -m venv .venv && .venv\Scripts\activate
    pip install -e .
    copy .env.example .env   # add your key
    minipi

## Features
- LangGraph loop (agent -> tools -> agent)
- Tools: read_file, write_file, list_files, bash (paths sandboxed to the workspace)
- Human-in-the-loop approval for write_file / bash via `interrupt()`
- Persistent sessions in SQLite (/new, /resume <id>)
- Context compaction: when history exceeds `MINIPI_COMPACT_TOKENS` (default 30000),
  older turns are summarized into a running summary; `/compact` forces it
- Eval harness: `minipi-eval` runs 8 tasks and reports pass/fail, tool calls, tokens
- Tests: `pip install -e ".[dev]" && pytest` (no API key needed)
