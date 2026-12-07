"""Example extension: read-only git tool, an approval-gated tool, a command, and a safety hook.

Install:  copy this file to ~/.minipi/extensions/  (or ./.minipi/extensions/)
"""
import subprocess

from langchain_core.tools import tool


@tool
def git_status() -> str:
    """Show `git status --short` for the workspace."""
    r = subprocess.run(["git", "status", "--short"], capture_output=True, text=True)
    return r.stdout or r.stderr or "(clean)"


@tool
def git_commit(message: str) -> str:
    """Stage all changes and commit them with the given message."""
    subprocess.run(["git", "add", "-A"], check=True)
    r = subprocess.run(["git", "commit", "-m", message], capture_output=True, text=True)
    return r.stdout or r.stderr


def block_destructive_bash(name: str, args: dict) -> str | None:
    """Veto obviously destructive shell commands before the user is even asked."""
    if name == "bash" and any(bad in args.get("command", "")
                              for bad in ("rm -rf", "git push --force", "format ")):
        return "Blocked by git_tools extension: destructive command."
    return None


def register(api):
    api.add_tool(git_status)                    # read-only: no approval
    api.add_tool(git_commit, dangerous=True)    # asks the user first
    api.on_tool_call(block_destructive_bash)
    api.add_system_prompt("Prefer git_status over running `git status` through bash. "
                          "Only call git_commit when the user explicitly asks to commit.")
    api.add_command("gs", lambda arg: git_status.invoke({}), "show git status")
