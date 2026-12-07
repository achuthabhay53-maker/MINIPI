"""Built-in tools. DANGEROUS tools require human approval before running."""
import subprocess
from pathlib import Path
from langchain_core.tools import tool

def root() -> Path:
    """Workspace root = current working directory (resolved at call time)."""
    return Path.cwd().resolve()


def _safe(path: str) -> Path:
    r = root()
    p = (r / path).resolve()
    if r not in p.parents and p != r:
        raise ValueError(f"Path escapes workspace: {path}")
    return p


@tool
def read_file(path: str) -> str:
    """Read a text file in the workspace."""
    return _safe(path).read_text(encoding="utf-8")[:50_000]


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a file in the workspace."""
    p = _safe(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {path}"


@tool
def list_files(pattern: str = "**/*") -> str:
    """List workspace files matching a glob pattern."""
    r = root()
    files = [str(p.relative_to(r)) for p in r.glob(pattern)
             if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts]
    return "\n".join(sorted(files)[:200]) or "(no matches)"


@tool
def bash(command: str) -> str:
    """Run a shell command in the workspace (30s timeout)."""
    try:
        r = subprocess.run(command, shell=True, cwd=root(), capture_output=True,
                           text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "Command timed out after 30s"
    return f"exit={r.returncode}\n{(r.stdout + r.stderr)[:10_000]}"


TOOLS = [read_file, write_file, list_files, bash]
DANGEROUS = {"write_file", "bash"}
