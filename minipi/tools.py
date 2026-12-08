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
def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Replace one exact occurrence of old_string with new_string in a file.
    old_string must match exactly once (include surrounding lines to make it
    unique); prefer this over write_file for changes to existing files."""
    p = _safe(path)
    text = p.read_text(encoding="utf-8")
    if not old_string:
        raise ValueError("old_string must not be empty")
    n = text.count(old_string)
    if n == 0:
        raise ValueError("old_string not found; read the file and copy it exactly")
    if n > 1:
        raise ValueError(f"old_string matches {n} times; add more surrounding context")
    p.write_text(text.replace(old_string, new_string, 1), encoding="utf-8")
    return f"Edited {path}"


NOISE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
              ".mypy_cache", ".ruff_cache", ".idea", ".vscode"}


def _is_noise(rel: Path) -> bool:
    """True for files inside cache/build/VCS folders, compiled files, egg-info."""
    return (any(part in NOISE_DIRS or part.endswith(".egg-info") for part in rel.parts)
            or rel.suffix in {".pyc", ".pyo"})


@tool
def list_files(pattern: str = "**/*") -> str:
    """List workspace files matching a glob pattern, relative to the workspace root.
    '*.py' matches only the top-level folder; use '**/*.py' to include every
    subdirectory. The default '**/*' lists everything except build/cache noise
    (.git, .venv, node_modules, __pycache__, caches, *.egg-info, *.pyc)."""
    r = root()
    files = sorted(str(p.relative_to(r)) for p in r.glob(pattern)
                   if p.is_file() and not _is_noise(p.relative_to(r)))
    out = "\n".join(files[:200]) or "(no matches)"
    if len(files) > 200:
        out += f"\n... ({len(files) - 200} more; use a narrower pattern)"
    return out


@tool
def bash(command: str) -> str:
    """Run a shell command in the workspace (30s timeout)."""
    try:
        r = subprocess.run(command, shell=True, cwd=root(), capture_output=True,
                           text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "Command timed out after 30s"
    return f"exit={r.returncode}\n{(r.stdout + r.stderr)[:10_000]}"


TOOLS = [read_file, write_file, edit_file, list_files, bash]
DANGEROUS = {"write_file", "edit_file", "bash"}
